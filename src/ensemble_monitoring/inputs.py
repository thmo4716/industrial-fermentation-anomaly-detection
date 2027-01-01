"""Strict read-only contracts for the frozen predecessor project."""
from pathlib import Path
import numpy as np
import pandas as pd
from src.monitoring.pipeline import (load_json, hash_file, fingerprints, verify_inputs, KEYS, DEVELOPMENT, TEST)
from src.ml_monitoring.pipeline import check_phase3, code_fingerprints
from .policy import positive_int

META = ["split","group","fault_batch","fault_active"]
POLICIES = {"vote_or","vote_majority","vote_and","rank_fusion"}

def validate(cfg):
    if cfg["experiments"] != ["A","B"] or cfg["preferred_experiment"] not in cfg["experiments"]:
        raise ValueError("Expected reviewed A/B experiments")
    core = cfg["core"]; models = cfg["models"]
    if len(core) < 3 or len(core)%2 != 1 or len(set(core))!=len(core) or not set(core)<=set(models):
        raise ValueError("Core must contain an odd number >=3 of unique configured detectors")
    if len({models[x]["family"] for x in core}) != len(core) or any(models[x].get("optional") for x in core):
        raise ValueError("One required vote per distinct family")
    if set(models)&POLICIES or any("__" in x or not x.isidentifier() for x in models):
        raise ValueError("Invalid or reserved detector ID")
    if any(v["phase"] not in (3,4) or v["name"] in ("batch_pca", "recipe") and k in core
           or v["name"].endswith("__batch") for k,v in models.items()):
        raise ValueError("Core/online detectors must be supported online models")
    if len({(v["phase"],v["name"]) for v in models.values()})!=len(models):
        raise ValueError("Duplicate detector")
    c = cfg["calibration"]; a=cfg["alarm"]
    for key in ("vote_persistence_samples","fusion_persistence_samples"):
        seq=c[key]
        if not seq or seq!=sorted(set(seq)) or not all(positive_int(x) for x in seq):
            raise ValueError(f"Invalid {key}")
    q=c["fusion_quantiles"]
    if not q or q!=sorted(set(q)) or not all(0<x<1 for x in q):
        raise ValueError("Fusion quantiles must be unique, ascending, strictly between 0 and 1")
    for key in ("clear_samples","critical_samples","critical_votes"):
        if not positive_int(a[key]): raise ValueError(f"Invalid {key}")
    if a["critical_votes"]>len(core) or not positive_int(c["min_training_rows"]) or not positive_int(cfg["explainability"]["top_k"]) or not positive_int(cfg["threads"]):
        raise ValueError("Invalid agreement/support or thread settings")
    for block in (c,cfg["selection"]):
        if not 0<block["min_coverage"]<=1 or not 0<block["max_alert_row_fraction"]<=1 or block["max_episodes_per_100h"]<=0:
            raise ValueError("Invalid alarm/coverage budget")
    if not set(cfg["selection"]["exclude"]) <= set(models):
        raise ValueError("Unknown selection exclusion")

def context(cfg):
    validate(cfg)
    base,p3,p4 = [Path(cfg[x]) for x in ("phase2_dir","phase3_dir","phase4_dir")]
    manifests={3:load_json(p3/"manifest.json"),4:load_json(p4/"manifest.json")}
    f3,f4=manifests.values()
    if f3["phase"]!=3 or f4["phase"]!=4: raise ValueError("Missing frozen Phase 3/4 fits")
    if f4["config"]["experiments"]!=cfg["experiments"]: raise ValueError("Experiment mismatch")
    if check_phase3(base,p3,f4["config"])!=(f4["phase2_fingerprints"],f4["phase3_fingerprints"]):
        raise ValueError("Predecessor fingerprints no longer match reviewed Phase 4 fit")
    if code_fingerprints()!=f4["code_hashes"]:
        raise ValueError("Phase 3/4 code changed; restore original frozen source")
    paths={3:p3,4:p4}
    for phase,root in paths.items():
        for rel,digest in manifests[phase]["model_hashes"].items():
            if hash_file(root/rel)!=digest: raise ValueError(f"Frozen model changed: {root/rel}")
        ev=load_json(root/"evaluation/manifest.json")
        if ev["phase"]!=phase or ev["fit_manifest_sha256"]!=hash_file(root/"manifest.json"):
            raise ValueError(f"Evaluation does not match frozen fit: Phase {phase}")
        if not ev.get("provisional_fault_window_metrics"):
            raise ValueError("Phase 5 event analysis requires completed predecessor provisional-event evaluations")
    _,meta,splits,dt=verify_inputs(base,cfg)
    if not dt==f3["sample_interval_hr"]==f4["sample_interval_hr"]:
        raise ValueError("Sampling interval changed")
    # A declared optional model may be absent only when neither experiment fitted it.
    active={}; skipped=[]
    for key,desc in cfg["models"].items():
        present=[desc["name"] in manifests[desc["phase"]]["specs"][e] for e in cfg["experiments"]]
        if not any(present) and desc.get("optional"): skipped.append(key); continue
        if not all(present): raise ValueError(f"Missing required or partial model {key}")
        active[key]=desc
    # Record both development and evaluation bytes now; fit uses ONLY development values.
    # Prior evaluation score files were not individually hashed by Phase 4: this binds
    # their present bytes, not an independent proof of historical immutability.
    hashes={}
    for phase,root in paths.items():
        for rel in ("manifest.json","evaluation/manifest.json"):
            hashes[f"phase{phase}/{rel}"]=hash_file(root/rel)
    for key,desc in active.items():
        root=paths[desc["phase"]]; name=desc["name"]
        for e in cfg["experiments"]:
            for prefix in ("","evaluation/"):
                rel=f"{prefix}{e}/{name}/scores.parquet"
                hashes[f"phase{desc['phase']}/{rel}"]=hash_file(root/rel)
    for rel in ("evaluation/benchmark_summary.csv","evaluation/paired_pca_metrics.csv","evaluation/paired_pca_event_metrics.csv"):
        hashes[f"phase4/{rel}"]=hash_file(p4/rel)
    for e in cfg["experiments"]:
        rel=f"evaluation/{e}/batch_pca/scores.parquet"
        hashes[f"phase3/{rel}"]=hash_file(p3/rel)
    hashes.update({f"phase2/{k}":v for k,v in fingerprints(base,cfg["experiments"]).items()})
    return {"base":base,"paths":paths,"manifests":manifests,"meta":meta,"splits":splits,"dt":dt,
            "active":active,"skipped":skipped,"hashes":hashes}

def expected_frame(ctx,e,development):
    m=ctx["meta"]; role=f"split_{e}"
    return (m.loc[m[role].isin(DEVELOPMENT if development else TEST),KEYS+[role,"group","fault_batch","fault_active"]]
            .rename(columns={role:"split"}).sort_values(["batch","tick"]).reset_index(drop=True))

def read_one(ctx,e,key,development,expected):
    d=ctx["active"][key]; root=ctx["paths"][d["phase"]]; folder=root/e/d["name"]
    model=load_json(folder/"model.json")
    for role,field in (("train","fit_batches"),("validation","calibration_batches")):
        if set(model[field])!=set(ctx["splits"].loc[ctx["splits"][f"split_{e}"].eq(role),"batch"]):
            raise ValueError(f"Unexpected {role} batches for {e}/{key}")
    limits=model["alarm"]["thresholds"]
    if not limits or not all(np.isfinite(v) and v>0 for v in limits.values()):
        raise ValueError(f"Invalid score thresholds for {e}/{key}")
    path=(folder if development else root/"evaluation"/e/d["name"])/"scores.parquet"
    s=pd.read_parquet(path,columns=KEYS+META+list(limits)+["eligible","alert","episode_start"])
    s=s.sort_values(["batch","tick"]).reset_index(drop=True)
    if s.duplicated(["batch","tick"]).any(): raise ValueError(f"Duplicate score keys: {key}")
    try: pd.testing.assert_frame_equal(s[KEYS+META],expected[KEYS+META],check_dtype=False,check_exact=True)
    except AssertionError as exc: raise ValueError(f"Score key/split mismatch: {e}/{key}") from exc
    for col in ("eligible","alert","episode_start"):
        if s[col].isna().any() or not pd.api.types.is_bool_dtype(s[col]): raise ValueError(f"Invalid flag {col}")
    ratio=(s[list(limits)]/pd.Series(limits)).max(axis=1,skipna=False)
    # Require finite scores for each eligible row; all ineligible rows masked.
    if not np.array_equal(np.isfinite(s[list(limits)].to_numpy()).all(axis=1),s.eligible.to_numpy()):
        raise ValueError(f"Eligibility differs from scores: {key}")
    if (s.alert & ~s.eligible).any() or (s.episode_start & ~s.alert).any():
        raise ValueError(f"Invalid frozen alarm flags: {key}")
    return s,ratio.where(s.eligible),model

def read_frame(ctx,e,development):
    frame=expected_frame(ctx,e,development)
    models={}
    for key in ctx["active"]:
        s,ratio,model=read_one(ctx,e,key,development,frame)
        models[key]=model
        for c in ("eligible","alert","episode_start"):
            frame[f"{key}__{c}"]=s[c]
        frame[f"{key}__ratio"]=ratio
        for c in model["alarm"]["thresholds"]:
            frame[f"{key}__score_{c}"]=s[c]
    return frame, models
