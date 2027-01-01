"""Read-only integrity and model-loading layer for Phase 6."""
from pathlib import Path
import platform
import numpy as np
import pandas as pd
import sklearn, joblib, yaml
from src.monitoring.pipeline import load_json, hash_file
from src.ml_monitoring.pipeline import load_detector
from src.ensemble_monitoring.inputs import context
from src.ensemble_monitoring.pipeline import code_hashes as phase5_code, runtime as phase5_runtime

def runtime():
    return {"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,
            "scikit-learn":sklearn.__version__,"joblib":joblib.__version__}

def code_hashes():
    # Include Phase 2 source helpers used at inference, which were not part of
    # predecessor model code fingerprints, and Phase 6 modules.
    here=Path(__file__).resolve().parent
    paths=list(here.glob("*.py"))+[here.parent/"features"/n for n in
        ["preprocessing.py","residual_features.py","batch_features.py","domain_features.py"]]
    return {str(p.relative_to(here.parent).as_posix()):hash_file(p) for p in sorted(paths)}

def validate_config(cfg):
    if (cfg["experiment"],cfg["primary"],cfg["confirmation"],cfg["retrospective"],cfg["recipe"])!=(
            "B","raw_dense","vote_and","batch_pca","recipe"):
        raise ValueError("Phase 6 is locked to the reviewed B architecture")
    root=Path(cfg["output_dir"]).resolve()
    if root.name!="phase6" or root.parent.name!="models":
        raise ValueError("Phase 6 output must end in models/phase6")
    if not isinstance(cfg["threads"],int) or cfg["threads"]<1 or not isinstance(cfg["explain_top_k"],int) or cfg["explain_top_k"]<1:
        raise ValueError("Invalid threads/top K")
    v=cfg["validation"]
    for k in ("minimum_normal_batches","minimum_fault_batches","minimum_normal_batches_per_strategy","bootstrap_replicates"):
        if not isinstance(v[k],int) or v[k]<1: raise ValueError(f"Invalid {k}")
    if not v["required_normal_strategies"] or len(v["required_normal_strategies"])!=len(set(v["required_normal_strategies"])):
        raise ValueError("Invalid operating strategy list")
    for k in ("minimum_coverage","max_normal_alert_row_fraction","minimum_primary_new_event_fraction",
              "minimum_confirmation_new_event_fraction","minimum_batch_fault_flag_fraction","maximum_batch_normal_flag_fraction"):
        if not 0<v[k]<=1: raise ValueError(f"Invalid {k}")
    if not np.isfinite(v["max_normal_episodes_per_100h"]) or v["max_normal_episodes_per_100h"]<=0:
        raise ValueError("Invalid alarm budget")

def predecessor(cfg, require_reviewed=True):
    validate_config(cfg)
    p5=Path(cfg["phase5_dir"])
    m=load_json(p5/"manifest.json"); ev=load_json(p5/"evaluation/manifest.json")
    if m["phase"]!=5 or ev["phase"]!=5 or ev["fit_manifest_sha256"]!=hash_file(p5/"manifest.json"):
        raise ValueError("Phase 5 evaluation does not match its calibration")
    if m["code_hashes"]!=phase5_code() or ev["code_hashes"]!=phase5_code():
        raise ValueError("Restore the corrected Phase 5 source frozen at calibration")
    if m["runtime"]!=phase5_runtime() or ev["runtime"]!=phase5_runtime():
        raise ValueError("Restore the Phase 5 scoring environment")
    ctx=context(m["config"])
    if ctx["hashes"]!=m["input_hashes"]: raise ValueError("Frozen predecessor files changed")
    for folder,hashes in ((p5,m["generated_hashes"]),(p5/"evaluation",ev["output_hashes"])):
        for rel,digest in hashes.items():
            if hash_file(folder/rel)!=digest: raise ValueError(f"Phase 5 artifact changed: {folder/rel}")
    result=load_json(p5/"evaluation/research_recommendation.json")
    if require_reviewed and (result["preferred_experiment"],result["research_lead"],result["retrospective_candidate"])!=(
            cfg["experiment"],cfg["primary"],cfg["retrospective"]):
        raise ValueError("Phase 5 recommendation differs from reviewed architecture")
    e=cfg["experiment"]
    policies=load_json(p5/e/"policies.json")
    policy=policies.get(cfg["confirmation"])
    if not policy or policy["kind"]!="vote" or policy["votes"]!=len(m["config"]["core"]):
        raise ValueError("No frozen AND confirmation policy")
    core=m["config"]["core"]
    if core!=["common_pca","common_dense","native_svm"]:
        raise ValueError("Unexpected core detector list")
    current=runtime()
    for k in ("numpy","scikit-learn","joblib"):
        if current[k]!=ctx["manifests"][4]["versions"][k]:
            raise ValueError(f"Restore the Phase 4 fitted {k} version")
    return ctx,m,ev,result,policy

def identity(cfg, require_reviewed=True):
    ctx,m,ev,result,policy=predecessor(cfg,require_reviewed)
    p5=Path(cfg["phase5_dir"])
    p2=load_json(ctx["base"]/"manifest.json")
    feature=yaml.safe_load(Path(cfg["feature_config"]).read_text(encoding="utf-8"))
    cols=p2["online_candidates"]
    if not set(cols)<=set(feature["variables"]) or float(feature["sampling_interval_hr"])!=ctx["dt"]:
        raise ValueError("Feature mapping or sampling interval differs from frozen inputs")
    return {"phase":6,"status":"research_only","config":cfg,"runtime":runtime(),"code_hashes":code_hashes(),
        "phase5_manifest_sha256":hash_file(p5/"manifest.json"),"phase5_evaluation_sha256":hash_file(p5/"evaluation/manifest.json"),
        "feature_config_sha256":hash_file(cfg["feature_config"]),"phase5_recommendation":result,
        "sample_interval_hr":ctx["dt"],"online_columns":cols,"confirmation_policy":policy,
        "alarm":m["config"]["alarm"],"core":m["config"]["core"],
        "warning":"Fixed after reviewed benchmark; independent validation not yet demonstrated."},ctx,m,feature

def load_bundle(cfg, saved, require_reviewed=True):
    current,ctx,m,feature=identity(cfg,require_reviewed)
    if current!=saved: raise ValueError("Phase 6 registered profile changed; do not revise after independent prediction")
    e=cfg["experiment"];p5=Path(cfg["phase5_dir"]);base=ctx["base"]
    ids=[cfg["primary"],*saved["core"],cfg["recipe"]]
    models={}; estimators={}
    for key in ids:
        desc=ctx["active"][key]; folder=ctx["paths"][desc["phase"]]/e/desc["name"]
        model=load_json(folder/"model.json")
        models[key]=model
        if desc["phase"]==4: estimators[key]=load_detector(folder,model)
    models["batch_pca"]=load_json(ctx["paths"][3]/e/"batch_pca/model.json")
    with np.load(p5/e/"rank_references.npz",allow_pickle=False) as z:
        refs={k:z[k] for k in saved["core"]}
    return {"profile":saved,"ctx":ctx,"feature":feature,"models":models,"estimators":estimators,"refs":refs,
            "reference":pd.read_parquet(base/e/"reference.parquet"),
            "reference_columns":load_json(base/"manifest.json")["experiments"][e]["reference_variables"]}
