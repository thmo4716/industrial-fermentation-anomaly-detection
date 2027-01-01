"""Phase 3 fit/calibrate and frozen held-out evaluation CLI."""
import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

from .pca import fit_pca,score_pca
from .rules import fit_rule,score_rule
from .alerts import alarm_flags,calibrate
from .evaluation import groups_summary,batch_summary,event_summary,point_metrics,matched_common_summary

KEYS=["batch","time_hr","tick"]
DEVELOPMENT={"train","validation"}
TEST={"normal_test","cross_strategy_test","fault_test"}

def load_json(path):return json.loads(Path(path).read_text(encoding="utf-8"))

def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+"\n",encoding="utf-8")

def hash_file(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()

def fingerprints(base, experiments):
    names=["manifest.json","metadata.parquet","batch_splits.csv","online/raw.parquet"]
    names += [f"{e}/{n}" for e in experiments for n in ["scalers.json","reference.parquet","residual.parquet","batch_features.parquet"]]
    return {n:hash_file(base/n) for n in names}

def verify_inputs(base,cfg):
    m=load_json(base/"manifest.json")
    dt=float(m["sample_interval_hr"])
    if not np.isfinite(dt) or dt<=0:raise ValueError("Invalid Phase 2 sampling interval")
    meta=pd.read_parquet(base/"metadata.parquet")
    splits=pd.read_csv(base/"batch_splits.csv")
    if len(meta)!=m["rows"] or meta.batch.nunique()!=m["batches"] or splits.batch.duplicated().any():
        raise ValueError("Inconsistent metadata counts")
    if set(meta.batch)!=set(splits.batch) or meta.duplicated(["batch","tick"]).any():
        raise ValueError("Inconsistent batch/tick keys")
    meta=meta.sort_values(["batch","tick"]).reset_index(drop=True)
    if not np.allclose(meta.time_hr,meta.tick*dt,rtol=0,atol=1e-7) or not meta.groupby("batch").tick.diff().dropna().eq(1).all():
        raise ValueError("Unexpected grid")
    if not meta.groupby("batch").tick.first().eq(1).all():raise ValueError("Unexpected initial tick")
    if not set(meta.fault_active.unique())<={0,1} or not set(meta.fault_batch.unique())<={0,1}:
        raise ValueError("Invalid fault labels")
    if (meta.fault_active>meta.fault_batch).any():raise ValueError("Active fault outside fault-designated batch")
    for e in cfg["experiments"]:
        role=f"split_{e}"
        for c in ["group",role,"fault_batch"]:
            expected=meta.batch.map(splits.set_index("batch")[c])
            if not expected.equals(meta[c]):raise ValueError(f"Inconsistent split value {c}")
        if set(meta[role]) - DEVELOPMENT - TEST:raise ValueError("Unexpected split")
        if not (meta.fault_batch.eq(1)==meta[role].eq("fault_test")).all():
            raise ValueError("Fault batch in non-test partition")
        train=sorted(splits.loc[splits[role].eq("train"),"batch"].astype(int))
        if train!=sorted(m["experiments"][e]["fit_batches"]):raise ValueError("Training assignment mismatch")
        sc=load_json(base/e/"scalers.json")
        for block in ["raw","residual","batch"]:
            if sorted(sc[block]["fit_batches"])!=train:raise ValueError("Phase 2 scaler fitted on unexpected batches")
        if set(meta.loc[meta[role].eq("validation"),"batch"]) & set(train):raise ValueError("Split overlap")
    return m,meta,splits,dt

def attach_online(frame,meta,e,partitions):
    # Input keys must match entire Phase 2 table; do not silently drop rows.
    if frame.duplicated(["batch","tick"]).any() or len(frame)!=len(meta):raise ValueError("Bad online feature keys")
    labels=meta[KEYS+["group",f"split_{e}","fault_active","fault_batch"]]
    joined=frame.merge(labels,on=KEYS,how="inner",validate="one_to_one")
    if len(joined)!=len(meta):raise ValueError("Missing or misaligned online keys")
    return joined.loc[joined[f"split_{e}"].isin(partitions)].rename(columns={f"split_{e}":"split"}).sort_values(["batch","tick"]).reset_index(drop=True)

def attach_batch(frame,splits,e,partitions):
    if frame.batch.duplicated().any() or set(frame.batch)!=set(splits.batch):raise ValueError("Bad batch feature keys")
    j=frame.merge(splits[["batch","group",f"split_{e}","fault_batch"]],on="batch",validate="one_to_one")
    return j.loc[j[f"split_{e}"].isin(partitions)].rename(columns={f"split_{e}":"split"}).sort_values("batch").reset_index(drop=True)

def derive_specs(base,m,cfg):
    """Use explicit Phase 2 training audit whitelist; common is intersection."""
    if set(cfg["experiments"])!={"A","B"}:raise ValueError("Both experiments required for common-variable analysis")
    sc={e:load_json(base/e/"scalers.json") for e in cfg["experiments"]}
    raw={e:[c for c in m["online_candidates"] if c in sc[e]["raw"]["parameters"]] for e in sc}
    z={e:[c+"__z" for c in raw[e] if c+"__z" in sc[e]["residual"]["parameters"]] for e in sc}
    common=[c for c in z["A"] if c in z["B"]]
    specs={}
    for e in sc:
        recipe=[c for c in raw[e] if all(c+"__"+suffix in sc[e]["residual"]["dropped"] and
             sc[e]["residual"]["dropped"][c+"__"+suffix]=="constant or near-constant in training" for suffix in ["residual","z","outside"])]
        if not recipe:raise ValueError(f"No recipe-conformance channels in {e}; inspect Phase 2 audit")
        if not z[e] or not common:raise ValueError("No eligible standardized residuals")
        batch=[c for c in cfg["batch_candidates"] if c in sc[e]["batch"]["parameters"]]
        unknown=set(cfg["batch_candidates"])-set(sc[e]["batch"]["parameters"])-set(sc[e]["batch"]["dropped"])
        if unknown:raise ValueError(f"Unknown batch candidates: {unknown}")
        specs[e]={
           "univariate":{"kind":"univariate","block":"raw","features":[c.removesuffix("__z") for c in z[e]]},
           "recipe":{"kind":"recipe","block":"raw","features":recipe},
           "raw_pca":{"kind":"pca","block":"raw","features":raw[e]},
           "residual_pca":{"kind":"pca","block":"residual","features":z[e]},
           "common_residual_pca":{"kind":"pca","block":"residual","features":common},
           "batch_pca":{"kind":"pca","block":"batch","features":batch}}
    return specs

def get_data(base,meta,splits,e,partitions):
    raw=attach_online(pd.read_parquet(base/"online/raw.parquet"),meta,e,partitions)
    residual=attach_online(pd.read_parquet(base/e/"residual.parquet"),meta,e,partitions)
    batch=attach_batch(pd.read_parquet(base/e/"batch_features.parquet"),splits,e,partitions)
    ref=pd.read_parquet(base/e/"reference.parquet")
    if ref.tick.duplicated().any():raise ValueError("Duplicate reference tick")
    return {"raw":raw,"residual":residual,"batch":batch},ref

def fit_model(frame,ref,spec,cfg):
    # Only normal TRAIN rows passed to model fit. Explicit feature whitelist.
    train=frame.loc[frame.split.eq("train")].reset_index(drop=True)
    if train.empty or train.fault_batch.any():raise ValueError("Invalid training rows")
    f=spec["features"]
    if spec["kind"]=="pca":
        batch=spec["block"]=="batch"
        if batch and len(f)>=len(train):
            raise ValueError("Batch PCA candidates must be fewer than independent training batches")
        model=fit_pca(train,f,cfg["pca"],cfg["pca"]["max_batch_components" if batch else "max_online_components"])
    else:
        model=fit_rule(train,ref,f,spec["kind"],cfg["recipe"]["absolute_tolerances"])
    model["block"]=spec["block"]
    model["fit_batches"]=sorted(map(int,train.batch.unique()))
    return model

def score(frame,ref,model):
    if model["kind"]=="pca":return score_pca(frame,model)
    return score_rule(frame,ref,model)

def contributions_at_alert_starts(scored,contributions,k,batch_model):
    """Top K by absolute contribution at first causal alert of each episode."""
    rows=[]
    for idx in scored.index[scored.episode_start]:
        base={"batch":int(scored.at[idx,"batch"]),"split":scored.at[idx,"split"]}
        if not batch_model:base.update(tick=int(scored.at[idx,"tick"]),time_hr=float(scored.at[idx,"time_hr"]))
        for metric,table in contributions.items():
            x=table.loc[idx].dropna()
            if x.empty:continue
            order=x.abs().sort_values(ascending=False,kind="stable").index[:k]
            full_sum=float(x.sum())
            for rank,c in enumerate(order,1):
                rows.append({**base,"statistic":metric,"rank":rank,"feature":c,
                    "contribution":float(x[c]),"full_contribution_sum":full_sum,
                    "score":float(scored.at[idx,metric])})
    return pd.DataFrame(rows,columns=["batch","split"]+([] if batch_model else ["tick","time_hr"])+["statistic","rank","feature","contribution","full_contribution_sum","score"])

def assemble(frame,scores,model,batch_model):
    keys=["batch"] if batch_model else KEYS
    out=frame[keys+["split","group","fault_batch"]+([] if batch_model else ["fault_active"])].copy()
    flags=alarm_flags(frame,scores,model["alarm"]["thresholds"],model["alarm"]["persistence"],batch_model)
    return pd.concat([out,scores,flags],axis=1)

def export_results(folder,scored,contrib,dt,k,batch_model,provisional=False):
    folder.mkdir(parents=True,exist_ok=True)
    scored.to_parquet(folder/"scores.parquet",index=False,compression="zstd")
    groups_summary(scored,dt,batch_model).to_csv(folder/"split_metrics.csv",index=False)
    batch_summary(scored,dt,batch_model).to_csv(folder/"batch_metrics.csv",index=False)
    contributions_at_alert_starts(scored,contrib,k,batch_model).to_csv(folder/"contributions.csv",index=False)
    if provisional and not batch_model:
        events=event_summary(scored,dt)
        events.to_csv(folder/"provisional_fault_events.csv",index=False)
        point_metrics(scored,dt).to_csv(folder/"provisional_point_metrics.csv",index=False)
        if not events.empty:
            supported=events[events.scorable]
            hits=supported[supported.detected]
            write_json(folder/"provisional_event_summary.json",{"total_events":len(events),
                "scorable_events":len(supported),"detected_events":len(hits),
                "detection_rate_among_scorable":float(len(hits)/len(supported)) if len(supported) else None,
                "detection_rate_all_events":float(len(hits)/len(events)),
                "new_episode_events":int(events.new_episode_within_event.sum()),
                "already_active_events":int(events.already_active_at_start.sum()),
                "median_latency_detected_hr":float(hits.latency_hr.median()) if len(hits) else None})

def fit(base,out,cfg):
    m,meta,splits,dt=verify_inputs(base,cfg)
    specs=derive_specs(base,m,cfg)
    summary=[]; model_hashes={}
    for e in cfg["experiments"]:
        frames,ref=get_data(base,meta,splits,e,DEVELOPMENT)
        for name,spec in specs[e].items():
            frame=frames[spec["block"]]
            batch_model=spec["block"]=="batch"
            model=fit_model(frame,ref,spec,cfg)
            scores,contrib=score(frame,ref,model)
            val=frame.split.eq("validation")
            if frame.loc[val,"fault_batch"].any():raise ValueError("Fault batch in calibration")
            minimum=cfg["recipe"]["min_score_threshold"] if name=="recipe" else 0.
            alarm,grid=calibrate(frame.loc[val],scores.loc[val],cfg["calibration"],dt,batch_model,minimum)
            model["alarm"]=alarm
            model["calibration_batches"]=sorted(map(int,frame.loc[val,"batch"].unique()))
            folder=out/e/name;folder.mkdir(parents=True)
            write_json(folder/"model.json",model)
            model_hashes[f"{e}/{name}/model.json"]=hash_file(folder/"model.json")
            grid.to_csv(folder/"calibration_grid.csv",index=False)
            scored=assemble(frame,scores,model,batch_model)
            export_results(folder,scored,contrib,dt,cfg["contribution_top_k"],batch_model)
            selected=grid.loc[grid.selected].iloc[0]
            summary.append({"experiment":e,"model":name,"input_features":len(model["features"]),
                "pca_components":model.get("n_components"),"explained_variance":model.get("explained_variance_fraction"),
                "quantile":alarm["quantile"],"persistence":alarm["persistence"],
                "validation_coverage":selected.coverage,"validation_episodes":selected.episodes,
                "validation_episodes_per_100h":selected.episodes_per_100h,
                "validation_flagged_batch_fraction":selected.flagged_batch_fraction,
                **{f"limit_{k}":v for k,v in alarm["thresholds"].items()}})
            print(f"{e}/{name}: {len(model['features'])} inputs, q={alarm['quantile']}, validation alarms={selected.episodes}",flush=True)
    pd.DataFrame(summary).to_csv(out/"development_summary.csv",index=False)
    write_json(out/"manifest.json",{"phase":3,"mode":"fit_and_calibrate","config":cfg,
               "phase2_fingerprints":fingerprints(base,cfg["experiments"]),"model_hashes":model_hashes,"specs":specs,
               "sample_interval_hr":dt,"note":"No held-out test scores produced. Models and limits frozen."})

def evaluate(base,root,out,cfg,provisional=False):
    frozen=load_json(root/"manifest.json")
    if frozen.get("phase")!=3 or frozen["config"]!=cfg:raise ValueError("Config differs from frozen fit")
    if fingerprints(base,cfg["experiments"])!=frozen["phase2_fingerprints"]:raise ValueError("Phase 2 inputs changed after fit")
    for n,digest in frozen["model_hashes"].items():
        if hash_file(root/n)!=digest:raise ValueError(f"Frozen model changed: {n}")
    m,meta,splits,dt=verify_inputs(base,cfg)
    summary=[]
    for e in cfg["experiments"]:
        frames,ref=get_data(base,meta,splits,e,TEST)
        for name,spec in frozen["specs"][e].items():
            model=load_json(root/e/name/"model.json")
            batch_model=model["block"]=="batch"
            frame=frames[model["block"]]
            if set(frame.batch)&(set(model["fit_batches"])|set(model["calibration_batches"])):
                raise ValueError("Held-out overlap")
            scores,contrib=score(frame,ref,model)
            scored=assemble(frame,scores,model,batch_model)
            folder=out/e/name
            export_results(folder,scored,contrib,dt,cfg["contribution_top_k"],batch_model,provisional)
            s=groups_summary(scored,dt,batch_model)
            s.insert(0,"model",name);s.insert(0,"experiment",e);summary.extend(s.to_dict("records"))
            print(f"Evaluated frozen {e}/{name}",flush=True)
    pd.DataFrame(summary).to_csv(out/"test_summary.csv",index=False)
    a,b=(pd.read_parquet(out/e/"common_residual_pca/scores.parquet") for e in ("A","B"))
    matched_common_summary(a,b,dt).to_csv(out/"matched_common_metrics.csv",index=False)
    write_json(out/"manifest.json",{"phase":3,"mode":"frozen_held_out_evaluation",
          "fit_manifest_sha256":hash_file(root/"manifest.json"),"provisional_fault_window_metrics":provisional,
          "warning":"Fault-window semantics provisional. Batch flagged fraction is not confirmed fault detection."})

def publish(staging,target,overwrite=False):
    if target.exists():
        if not overwrite:raise FileExistsError(target)
        if not (target/"manifest.json").is_file():raise FileExistsError("Unrecognized output; move it aside")
        backup=Path(tempfile.mkdtemp(prefix=".phase3-backup-",dir=target.parent));backup.rmdir()
        target.rename(backup)
        try:staging.rename(target)
        except Exception:backup.rename(target);raise
        shutil.rmtree(backup)
    else:staging.rename(target)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["fit","evaluate"])
    p.add_argument("--config",default="config/monitoring_config.yaml")
    p.add_argument("--overwrite",action="store_true",help="Only replace existing development fit before test evaluation")
    p.add_argument("--provisional-events",action="store_true",help="Evaluate candidate fault-reference intervals; experimental")
    args=p.parse_args()
    with open(args.config,encoding="utf-8") as f:cfg=yaml.safe_load(f)
    base=Path(cfg["phase2_dir"]);target=Path(cfg["output_dir"])
    if target.resolve().name!="phase3" or target.resolve().parent.name!="models":
        raise ValueError("output_dir must end in models/phase3")
    if args.action=="fit":
        if args.provisional_events:raise ValueError("Provisional events flag is for evaluation only")
        if (target/"evaluation").exists():raise FileExistsError("Test evaluation exists. Do not tune after test inspection; archive only for new experiment.")
        if target.exists() and not args.overwrite:raise FileExistsError("Development fit exists; --overwrite only before held-out evaluation")
        if target.exists() and not (target/"manifest.json").is_file():raise FileExistsError("Unrecognized output directory")
        destination=target
    else:
        if args.overwrite:raise ValueError("Held-out evaluation cannot be overwritten")
        if not (target/"manifest.json").is_file():raise FileNotFoundError("Run fit first")
        destination=target/"evaluation"
        if destination.exists():raise FileExistsError("Held-out evaluation already exists")
    destination.parent.mkdir(parents=True,exist_ok=True)
    staging=Path(tempfile.mkdtemp(prefix=".phase3-staging-",dir=destination.parent))
    try:
        if args.action=="fit":fit(base,staging,cfg)
        else:evaluate(base,target,staging,cfg,args.provisional_events)
        publish(staging,destination,args.overwrite)
    finally:
        if staging.exists():shutil.rmtree(staging)
    print("Complete:",destination)

if __name__=="__main__":main()
