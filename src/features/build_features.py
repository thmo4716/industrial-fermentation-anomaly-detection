"""Generate feature blocks, train-only references and scaler manifests."""
import argparse
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.split_batches import make_splits
from .preprocessing import (KEYS, META, candidate_columns, fit_scaler,
                            load_yaml, read_phase1)
from .golden_batch import fit_reference
from .residual_features import apply_reference
from .temporal_features import build_temporal
from .domain_features import build_domain
from .batch_features import build_batch

def write_parquet(df, path):
    path.parent.mkdir(parents=True,exist_ok=True)
    df.to_parquet(path,index=False,engine="pyarrow",compression="zstd")

def write_json(value,path):
    path.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def feature_cols(frame, keys):
    return [c for c in frame if c not in keys]

def audit_block(frame, keys, train, name):
    cols = feature_cols(frame,keys)
    values = frame[cols].to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError(f"Infinite values in {name}")
    scaler = fit_scaler(frame,train,cols)
    train_frame = frame.loc[frame.batch.isin(train),cols]
    audit = pd.DataFrame({"feature":cols,"training_missing":train_frame.isna().sum().to_numpy(),
                          "training_rows":len(train_frame),
                          "retained_for_scaling":[c in scaler["parameters"] for c in cols],
                          "exclusion_reason":[scaler["dropped"].get(c,"") for c in cols]})
    return scaler,audit

def build(df, cfg, split_cfg, out):
    """Write to an empty staging directory. Returns manifest."""
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    assignments = make_splits(df,split_cfg)
    assignments.to_csv(out/"batch_splits.csv",index=False)
    meta = df[META].merge(assignments[["batch","group","split_A","split_B"]],on="batch",validate="many_to_one",sort=False)
    write_parquet(meta,out/"metadata.parquet")
    dt = cfg["sampling_interval_hr"]
    columns = candidate_columns(cfg)
    raw = df[KEYS+columns].copy()
    temporal = build_temporal(df,columns,cfg["temporal"],dt)
    domain = build_domain(df,dt,cfg["domain"])
    shared = {"raw":raw,"temporal":temporal,"domain":domain}
    for name,frame in shared.items():
        if not frame[KEYS].equals(raw[KEYS]):
            raise ValueError(f"Key misalignment: {name}")
        write_parquet(frame,out/"online"/f"{name}.parquet")
    manifest = {"rows":len(df),"batches":int(df.batch.nunique()),"keys":KEYS,
                "sample_interval_hr":dt,"online_candidates":columns,"shared_blocks":{},
                "experiments":{},"label_columns":["fault_active","fault_batch"],
                "reference_semantics":"historical training-only, elapsed tick, no extrapolation",
                "provisional_fault_semantics":True,
                "model_input_rule":"Use scaler parameter names only; keys, labels, split assignments and context are not predictors."}
    for name,frame in shared.items():
        manifest["shared_blocks"][name] = {"columns":len(feature_cols(frame,KEYS)),
                                           "rows":len(frame)}
    for experiment, split in split_cfg["experiments"].items():
        train = split["train"]
        exp = out/experiment
        exp.mkdir()
        # Exclude raw training-constant variables from reference fitting, not ingestion.
        raw_scaler = fit_scaler(raw,train,columns)
        reference_cols = list(raw_scaler["parameters"])
        if not reference_cols:
            raise ValueError("All candidate variables constant in training")
        reference = fit_reference(df,reference_cols,train,cfg["reference"])
        residual = apply_reference(df,reference,reference_cols)
        if not residual[KEYS].equals(raw[KEYS]):
            raise ValueError("Residual key misalignment")
        write_parquet(reference,exp/"reference.parquet")
        write_parquet(residual,exp/"residual.parquet")
        batch, coverage, context = build_batch(df,columns,residual,dt)
        # Cumulative totals are valid only in the retrospective dataset.
        totals = domain.groupby("batch",as_index=False).last()
        total_cols = [c for c in totals if c.endswith("__cumulative_nominal_l")]
        batch = batch.merge(totals[["batch"]+total_cols],on="batch",validate="one_to_one")
        write_parquet(batch,exp/"batch_features.parquet")
        write_parquet(coverage,exp/"batch_reference_coverage.parquet")
        if not (out/"batch_context.parquet").exists():
            write_parquet(context,out/"batch_context.parquet")
        support_ticks = reference.loc[reference.supported,"tick"]
        support = meta[["batch","group",f"split_{experiment}"]].copy()
        support["supported"] = meta.tick.isin(support_ticks)
        support.groupby(["group",f"split_{experiment}"]).supported.agg(supported_rows="sum",total_rows="count",coverage="mean").reset_index().to_csv(exp/"reference_coverage_by_split.csv",index=False)
        # Retain unscaled values for auditing and ablation. Phase 3 will apply
        # these independent training-only transforms after selecting blocks.
        scalers = {}
        for name, frame in {**shared,"residual":residual,"batch":batch}.items():
            keys = ["batch"] if name=="batch" else KEYS
            scaler,audit = audit_block(frame,keys,train,name)
            scalers[name]=scaler
            audit.to_csv(exp/f"{name}_training_audit.csv",index=False)
        write_json(scalers,exp/"scalers.json")
        manifest["experiments"][experiment]={"fit_batches":train,
              "reference_variables":reference_cols,"supported_ticks":int(reference.supported.sum()),
              "last_supported_time_hr":float(reference.loc[reference.supported,"time_hr"].max()) if len(support_ticks) else None,
              "feature_counts":{k:len(v["parameters"]) for k,v in scalers.items()}}
        print(f"Experiment {experiment}: {len(train)} training batches, {len(reference_cols)} reference variables, {len(support_ticks)} supported ticks",flush=True)
    write_json(manifest,out/"manifest.json")
    return manifest

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--project",default="config/project_config.yaml")
    p.add_argument("--features",default="config/feature_config.yaml")
    p.add_argument("--splits",default="config/split_config.yaml")
    p.add_argument("--overwrite",action="store_true",help="Replace only the generated Phase 2 directory")
    args=p.parse_args()
    cfg=load_yaml(args.features)
    target=Path(cfg["output_dir"])
    # Protect source folders even if a path was accidentally edited.
    if target.resolve().name != "phase2" or target.resolve().parent.name != "features":
        raise ValueError("output_dir must end in features/phase2")
    if target.exists() and not args.overwrite:
        raise FileExistsError(f"{target} exists; use --overwrite only to rebuild Phase 2 outputs")
    if target.exists() and not (target/"manifest.json").is_file():
        raise FileExistsError(f"{target} is not a recognized completed Phase 2 output; move it aside")
    df=read_phase1(load_yaml(args.project),cfg)
    target.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix=".phase2-staging-",dir=target.parent))
    backup=None
    try:
        build(df,cfg,load_yaml(args.splits),staging)
        if target.exists():
            backup=Path(tempfile.mkdtemp(prefix=".phase2-backup-",dir=target.parent))
            backup.rmdir()
            target.rename(backup)
        try:
            staging.rename(target)
        except Exception:
            if backup is not None:
                backup.rename(target)
            raise
        if backup is not None:
            shutil.rmtree(backup)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    print("Complete:",target/"manifest.json")

if __name__=="__main__":
    main()
