"""Phase 4 CLI. Frozen Phase 3 benchmark, training-only model fits, normal-validation limits."""
import argparse
import importlib.metadata
import platform
import shutil
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from threadpoolctl import threadpool_limits

from src.monitoring.pipeline import (
    DEVELOPMENT, TEST, load_json, write_json, hash_file, fingerprints, verify_inputs,
    get_data, assemble, export_results, publish
)
from src.monitoring.alerts import calibrate
from src.monitoring.evaluation import groups_summary, matched_common_summary
from .models import fit_detector, score_detector, tensorflow_module
from .reporting import aggregate_model, paired_reports

BLOCKS = {"raw": ("raw", "raw_pca"), "residual": ("residual", "residual_pca"),
          "common_residual": ("residual", "common_residual_pca"), "batch": ("batch", "batch_pca")}
BASELINES = ["univariate", "recipe", "raw_pca", "residual_pca", "common_residual_pca", "batch_pca"]


def code_fingerprints():
    here = Path(__file__).resolve().parent
    return {str(p.relative_to(here.parent)): hash_file(p)
            for folder in (here, here.parent/"monitoring") for p in sorted(folder.glob("*.py"))}


def versions(use_lstm):
    d = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
         "scikit-learn": sklearn.__version__, "joblib": joblib.__version__}
    if use_lstm:
        d["tensorflow"] = tensorflow_module().__version__
    return d


def validate_config(cfg):
    if cfg["experiments"] != ["A", "B"]:
        raise ValueError("Both frozen Phase 3 experiments are required, in A/B order")
    for key, allowed in [("online_blocks", {"raw","residual","common_residual"}),
                         ("online_algorithms", {"isolation_forest","one_class_svm","dense_autoencoder"}),
                         ("batch_algorithms", {"isolation_forest","one_class_svm"})]:
        items = cfg["models"][key]
        if not isinstance(items, list) or len(set(items)) != len(items) or not set(items) <= allowed:
            raise ValueError(f"Invalid or duplicate {key}")
    if cfg["lstm_autoencoder"]["enabled"]:
        blocks = cfg["lstm_autoencoder"]["blocks"]
        if not blocks or len(set(blocks)) != len(blocks) or not set(blocks) <= {"raw","residual","common_residual"}:
            raise ValueError("Invalid LSTM blocks")
        tensorflow_module()
    if not cfg["models"]["online_algorithms"] and not cfg["models"]["batch_algorithms"] and not cfg["lstm_autoencoder"]["enabled"]:
        raise ValueError("No detectors configured")
    for name in ["isolation_forest","one_class_svm","dense_autoencoder","lstm_autoencoder"]:
        if not isinstance(cfg[name]["max_train_rows"], int) or cfg[name]["max_train_rows"] < 3:
            raise ValueError("Invalid training row cap")
    if not 0 < cfg["one_class_svm"]["nu"] < 1:
        raise ValueError("One-Class SVM nu must be between 0 and 1")
    if cfg["dense_autoencoder"]["epochs"] < 1 or cfg["lstm_autoencoder"]["epochs"] < 1:
        raise ValueError("Epoch budget must be positive")
    if not isinstance(cfg["threads"], int) or cfg["threads"] < 1:
        raise ValueError("threads must be a positive integer")


def check_phase3(base, phase3, cfg):
    """Require the exact frozen Phase 3 data, model files, policy and test artefacts."""
    manifest = load_json(phase3/"manifest.json")
    if manifest.get("phase") != 3 or manifest["config"]["experiments"] != cfg["experiments"]:
        raise ValueError("Expected frozen Phase 3 A/B fit")
    if cfg["calibration"] != manifest["config"]["calibration"]:
        raise ValueError("Phase 4 alarm policy must match frozen Phase 3 calibration")
    digest = fingerprints(base, cfg["experiments"])
    if digest != manifest["phase2_fingerprints"]:
        raise ValueError("Phase 2 files differ from frozen Phase 3; restore reviewed 25% reference-floor build")
    for rel, expected in manifest["model_hashes"].items():
        if hash_file(phase3/rel) != expected:
            raise ValueError(f"Phase 3 model changed: {rel}")
    ev = load_json(phase3/"evaluation/manifest.json")
    if ev.get("phase") != 3 or ev["fit_manifest_sha256"] != hash_file(phase3/"manifest.json"):
        raise ValueError("Phase 3 evaluation does not match frozen fit")
    names = ["manifest.json", "evaluation/manifest.json", "evaluation/test_summary.csv",
             "evaluation/matched_common_metrics.csv"]
    for e in cfg["experiments"]:
        for name in BASELINES:
            names.append(f"evaluation/{e}/{name}/scores.parquet")
    baseline_hashes = {n: hash_file(phase3/n) for n in names}
    return digest, baseline_hashes


def derive_specs(phase3, cfg):
    """Use the exact Phase 3 *fitted* feature names, never discover from test rows."""
    specs = {}
    common = []
    for e in cfg["experiments"]:
        sources = {}
        for name, (block, baseline) in BLOCKS.items():
            model = load_json(phase3/e/baseline/"model.json")
            if model["block"] != block:
                raise ValueError("Unexpected Phase 3 feature block")
            features = model["features"]
            sources[name] = {"feature_set": name, "block": block, "baseline": baseline,
                             "features": features, "batch_model": block == "batch"}
        common.append(sources["common_residual"]["features"])
        specs[e] = {}
        def add(algorithm, name):
            specs[e][f"{algorithm}__{name}"] = {**sources[name], "algorithm": algorithm}
        for block in cfg["models"]["online_blocks"]:
            for alg in cfg["models"]["online_algorithms"]:
                add(alg, block)
        for alg in cfg["models"]["batch_algorithms"]:
            add(alg, "batch")
        if cfg["lstm_autoencoder"]["enabled"]:
            for block in cfg["lstm_autoencoder"]["blocks"]:
                add("lstm_autoencoder", block)
        if not specs[e]:
            raise ValueError("Model grid is empty")
    if common[0] != common[1]:
        raise ValueError("Phase 3 common residual feature lists differ across experiments")
    return specs


def save_detector(folder, estimator, model):
    folder.mkdir(parents=True)
    if model["algorithm"] == "lstm_autoencoder":
        name = "estimator.keras"
        estimator.save(folder/name)
    else:
        name = "estimator.joblib"
        joblib.dump(estimator, folder/name, compress=3)
    model["estimator_file"] = name
    write_json(folder/"model.json", model)
    return ("model.json", name)


def load_detector(folder, model):
    # Only call after verifying frozen model file hashes and library versions.
    if model["algorithm"] == "lstm_autoencoder":
        return tensorflow_module().keras.models.load_model(folder/model["estimator_file"], compile=False)
    return joblib.load(folder/model["estimator_file"])


def fit(base, phase3, out, cfg):
    validate_config(cfg)
    hashes, baseline_hashes = check_phase3(base, phase3, cfg)
    manifest, meta, splits, dt = verify_inputs(base, cfg)
    specs = derive_specs(phase3, cfg)
    reports, model_hashes = [], {}
    for e in cfg["experiments"]:
        frames, _ = get_data(base, meta, splits, e, DEVELOPMENT)
        for name, spec in specs[e].items():
            frame = frames[spec["block"]]
            train = frame.loc[frame.split.eq("train")].reset_index(drop=True)
            val = frame.split.eq("validation")
            if not val.any() or frame.loc[val,"fault_batch"].ne(0).any():
                raise ValueError("Invalid normal validation data")
            print(f"Fitting {e}/{name}", flush=True)
            estimator, model = fit_detector(train, spec["features"], spec["algorithm"], cfg, spec["batch_model"])
            model.update({"block":spec["block"], "feature_set":spec["feature_set"], "baseline":spec["baseline"],
                          "calibration_batches":sorted(map(int, frame.loc[val,"batch"].unique()))})
            scores, contributions = score_detector(frame, estimator, model)
            model["alarm"], grid = calibrate(frame.loc[val], scores.loc[val], cfg["calibration"], dt, spec["batch_model"])
            folder = out/e/name
            for file in save_detector(folder, estimator, model):
                model_hashes[f"{e}/{name}/{file}"] = hash_file(folder/file)
            grid.to_csv(folder/"calibration_grid.csv", index=False)
            scored = assemble(frame, scores, model, spec["batch_model"])
            export_results(folder, scored, contributions, dt, cfg["contribution_top_k"], spec["batch_model"])
            selected = grid.loc[grid.selected].iloc[0]
            reports.append({"experiment":e, "model":name, "algorithm":spec["algorithm"], "feature_set":spec["feature_set"],
                "input_features":len(model["features"]), "window_samples":model["window_samples"],
                "training_batches":len(model["fit_batches"]), "calibration_batches":len(model["calibration_batches"]),
                "training_examples":model["eligible_training_examples"], "sampled_training_examples":model["sampled_training_examples"],
                "final_training_loss":model["training_loss"][-1] if model["training_loss"] else None,
                **{f"validation_{k}":v for k,v in selected.to_dict().items()}})
    pd.DataFrame(reports).to_csv(out/"development_summary.csv", index=False)
    # Recheck inputs after fit and before publishing frozen metadata.
    if check_phase3(base, phase3, cfg) != (hashes, baseline_hashes):
        raise ValueError("Input or baseline changed during fit")
    write_json(out/"manifest.json", {"phase":4, "mode":"fit_and_calibrate", "config":cfg,
        "phase2_fingerprints":hashes, "phase3_fingerprints":baseline_hashes,
        "model_hashes":model_hashes, "code_hashes":code_fingerprints(), "specs":specs,
        "sample_interval_hr":dt, "versions":versions(cfg["lstm_autoencoder"]["enabled"]),
        "note":"No Phase 4 held-out scores generated; Phase 3 benchmark already inspected."})


def evaluate(base, phase3, root, out, cfg, provisional=False):
    validate_config(cfg)
    frozen = load_json(root/"manifest.json")
    if frozen.get("phase") != 4 or frozen["config"] != cfg:
        raise ValueError("Phase 4 config differs from frozen fit")
    if check_phase3(base, phase3, cfg) != (frozen["phase2_fingerprints"], frozen["phase3_fingerprints"]):
        raise ValueError("Phase 2 inputs or Phase 3 benchmarks changed")
    if code_fingerprints() != frozen["code_hashes"]:
        raise ValueError("Scoring code changed since fit")
    current = versions(cfg["lstm_autoencoder"]["enabled"])
    for key in ("scikit-learn","numpy","joblib","tensorflow"):
        if current.get(key) != frozen["versions"].get(key):
            raise ValueError(f"Runtime {key} changed; restore the fitted environment")
    for name, digest in frozen["model_hashes"].items():
        if hash_file(root/name) != digest:
            raise ValueError(f"Frozen model changed: {name}")
    manifest, meta, splits, dt = verify_inputs(base, cfg)
    summaries, combined, paired, paired_events = [], [], [], []
    for e in cfg["experiments"]:
        frames, _ = get_data(base, meta, splits, e, TEST)
        baseline_frames = {}
        for name in BASELINES:
            b = pd.read_parquet(phase3/"evaluation"/e/name/"scores.parquet")
            baseline_frames[name] = b
            combined.append({"source":"phase3", "experiment":e,"model":name,
                **aggregate_model(b, dt, name=="batch_pca", provisional)})
        for name, spec in frozen["specs"][e].items():
            model = load_json(root/e/name/"model.json")
            frame = frames[spec["block"]]
            if set(frame.batch) & (set(model["fit_batches"]) | set(model["calibration_batches"])):
                raise ValueError("Held-out batch overlaps fit/calibration")
            estimator = load_detector(root/e/name, model)
            scores, contributions = score_detector(frame, estimator, model)
            scored = assemble(frame, scores, model, spec["batch_model"])
            export_results(out/e/name, scored, contributions, dt, cfg["contribution_top_k"], spec["batch_model"], provisional)
            identity = {"experiment":e,"model":name,"algorithm":spec["algorithm"],"feature_set":spec["feature_set"]}
            summaries.extend({**identity, **r} for r in groups_summary(scored, dt, spec["batch_model"]).to_dict("records"))
            combined.append({"source":"phase4", **identity, **aggregate_model(scored, dt, spec["batch_model"], provisional)})
            rm, re = paired_reports(scored, baseline_frames[spec["baseline"]], dt, spec["batch_model"], provisional)
            paired.extend({**identity,"phase3_model":spec["baseline"],**r} for r in rm)
            paired_events.extend({**identity,"phase3_model":spec["baseline"],**r} for r in re)
            print(f"Evaluated {e}/{name}", flush=True)
    matched = []
    for name, spec in frozen["specs"]["A"].items():
        if spec["feature_set"] != "common_residual":
            continue
        a,b = (pd.read_parquet(out/e/name/"scores.parquet") for e in ("A","B"))
        matched.extend({"model":name,"algorithm":spec["algorithm"],**r}
                       for r in matched_common_summary(a,b,dt).to_dict("records"))
    pd.DataFrame(summaries).to_csv(out/"test_summary.csv", index=False)
    pd.DataFrame(combined).to_csv(out/"benchmark_summary.csv", index=False)
    pd.DataFrame(paired).to_csv(out/"paired_pca_metrics.csv", index=False)
    if paired_events:
        pd.DataFrame(paired_events).to_csv(out/"paired_pca_event_metrics.csv", index=False)
    if matched:
        pd.DataFrame(matched).to_csv(out/"matched_common_metrics.csv", index=False)
    write_json(out/"manifest.json", {"phase":4, "mode":"frozen_benchmark_evaluation",
        "fit_manifest_sha256":hash_file(root/"manifest.json"),
        "provisional_fault_window_metrics":provisional,
        "warning":"Previously reviewed Phase 3 test set is a research benchmark, not a fresh blind holdout."})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["fit","evaluate"])
    p.add_argument("--config", default="config/ml_monitoring.yaml")
    p.add_argument("--overwrite", action="store_true", help="Replace development fit before evaluation only")
    p.add_argument("--provisional-events", action="store_true")
    args = p.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    base, phase3, target = (Path(cfg[k]) for k in ["phase2_dir","phase3_dir","output_dir"])
    if target.resolve().name != "phase4" or target.resolve().parent.name != "models":
        raise ValueError("output_dir must end in models/phase4")
    if target.resolve() in {base.resolve(),phase3.resolve()}:
        raise ValueError("Cannot modify earlier-phase directories")
    if args.action == "fit":
        if args.provisional_events:
            raise ValueError("Fault events can only be scored during evaluate")
        if (target/"evaluation").exists():
            raise FileExistsError("Evaluation exists; do not tune after viewing the benchmark")
        if target.exists() and (not args.overwrite or not (target/"manifest.json").is_file()):
            raise FileExistsError("Existing development output; --overwrite only before evaluation")
        destination = target
    else:
        if args.overwrite:
            raise ValueError("Evaluation cannot be overwritten")
        if not (target/"manifest.json").is_file():
            raise FileNotFoundError("Run fit first")
        destination = target/"evaluation"
        if destination.exists():
            raise FileExistsError("Evaluation already exists")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".phase4-staging-", dir=destination.parent))
    try:
        with threadpool_limits(limits=cfg["threads"]):
            if args.action == "fit":
                fit(base, phase3, staging, cfg)
            else:
                evaluate(base, phase3, target, staging, cfg, args.provisional_events)
        publish(staging, destination, args.overwrite)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print("Complete:", destination)

if __name__ == "__main__":
    main()
