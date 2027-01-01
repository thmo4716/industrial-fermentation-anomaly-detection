"""Register the fixed research architecture; replay, infer, or independently validate."""
import argparse
import json
import glob
from pathlib import Path
import re
import shutil
import tempfile
import time
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits
from src.monitoring.pipeline import KEYS,load_json,write_json,hash_file,publish
from .artifacts import identity,load_bundle
from .inference import canonical,extract_input,online,completed_batches
from .validation import verify_independent,evaluate

def run_folder(root,run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}",run_id):
        raise ValueError("Run ID must be a safe slug, 1–64 characters")
    return root/"runs"/run_id

def read_table(path):
    path=Path(path)
    if path.suffix.lower()==".parquet":return pd.read_parquet(path)
    if path.suffix.lower()==".csv":return pd.read_csv(path)
    raise ValueError("Use CSV or Parquet")

def write_table(path,frame):
    path=Path(path)
    if path.exists():raise FileExistsError(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.suffix.lower()==".csv":frame.to_csv(path,index=False)
    elif path.suffix.lower()==".parquet":frame.to_parquet(path,index=False,compression="zstd")
    else:raise ValueError("Use CSV or Parquet")

def hashes(folder):
    return {p.relative_to(folder).as_posix():hash_file(p) for p in sorted(folder.rglob("*")) if p.is_file()}

def verify_hashes(folder,expected):
    for rel,h in expected.items():
        if hash_file(folder/rel)!=h:raise ValueError(f"Run artifact changed: {rel}")

def atomic_dir(dest,writer):
    if dest.exists():raise FileExistsError(f"{dest} exists; never overwrite a registered profile or completed run")
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=".phase6-staging-",dir=dest.parent))
    try:
        writer(stage);publish(stage,dest)
    finally:
        if stage.exists():shutil.rmtree(stage)

def parity(raw,wide,retrospective,bundle):
    """Validate re-inference of a historical holdout batch against original frozen score/flag output."""
    ctx=bundle["ctx"];profile=bundle["profile"];e=profile["config"]["experiment"]
    ids=raw.batch.unique(); rows=[]
    def chk(key,actual,expected,columns):
        if len(actual)!=len(expected):raise ValueError(f"Parity row-count mismatch: {key}")
        for c in columns:
            x=actual[c].to_numpy();y=expected[c].to_numpy()
            if c in ("eligible","alert","episode_start","critical","severity","critical_start"):
                ok=np.array_equal(x,y)
            else:ok=np.allclose(x,y,rtol=1e-5,atol=1e-8,equal_nan=True)
            if not ok:raise ValueError(f"Frozen replay parity failed: {key}/{c}")
            rows.append({"channel":key,"field":c,"passed":True,"rows":len(x)})
    for key in [profile["config"]["primary"],*profile["core"],profile["config"]["recipe"]]:
        desc=ctx["active"][key];p=ctx["paths"][desc["phase"]]/"evaluation"/e/desc["name"]/"scores.parquet"
        expected=pd.read_parquet(p);expected=expected[expected.batch.isin(ids)].sort_values(["batch","tick"]).reset_index(drop=True)
        pd.testing.assert_frame_equal(wide[KEYS],expected[KEYS],check_dtype=False,check_exact=True)
        stats=list(bundle["models"][key]["alarm"]["thresholds"])
        actual=pd.DataFrame({c:wide[f"{key}__score_{c}"] for c in stats})
        for c in ("eligible","alert","episode_start"):actual[c]=wide[f"{key}__{c}"]
        chk(key,actual,expected,stats+["eligible","alert","episode_start"])
    p=Path(profile["config"]["phase5_dir"])/"evaluation"/e/profile["config"]["confirmation"]/"scores.parquet"
    expected=pd.read_parquet(p);expected=expected[expected.batch.isin(ids)].sort_values(["batch","tick"]).reset_index(drop=True)
    pd.testing.assert_frame_equal(wide[KEYS],expected[KEYS],check_dtype=False,check_exact=True)
    fields=["eligible","alert","episode_start","critical","critical_start","severity","vote_count","fusion_score","policy_score"]
    chk("confirmation",pd.DataFrame({c:wide[f"confirmation__{c}"] for c in fields}),expected,fields)
    expected=pd.read_parquet(ctx["paths"][3]/"evaluation"/e/"batch_pca/scores.parquet")
    expected=expected[expected.batch.isin(ids)].sort_values("batch").reset_index(drop=True)
    chk("retrospective",retrospective,expected,["eligible","alert","t2","spe"])
    return pd.DataFrame(rows)

def write_prediction(stage,raw,bundle,mode,complete,profile_hash,source=None,provenance=None,truth=None):
    wide,(contrib,reference)=online(raw,bundle)
    batch,bparts=completed_batches(raw,bundle,complete)
    reference_profile=bundle["reference"].loc[bundle["reference"].tick.isin(raw.tick)]
    for name,df in (("telemetry",raw),("online_scores",wide),("reference_profile",reference_profile)):
        write_table(stage/(name+".parquet"),df)
    for name,df in (("feature_contributions",contrib),("reference_diagnostics",reference),
                    ("retrospective",batch),("retrospective_contributions",bparts)):
        write_table(stage/(name+".csv"),df)
    if mode=="reviewed_replay":
        write_table(stage/"replay_parity.csv",parity(raw,wide,bundle=bundle,retrospective=batch))
        write_table(stage/"reviewed_truth.csv",truth)
    if provenance is not None:write_table(stage/"provenance.csv",provenance)
    write_json(stage/"manifest.json",{"phase":6,"mode":mode,"profile_sha256":profile_hash,
        "source":source,"complete":bool(complete),"sample_interval_hr":bundle["profile"]["sample_interval_hr"],
        "batches":sorted(map(int,raw.batch.unique())),"rows":len(raw),"output_hashes":hashes(stage),
        "warning":"Research inference only; no process control or release decision."})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default="config/deployment.yaml",help="Global option before action")
    sub=p.add_subparsers(dest="action",required=True)
    sub.add_parser("register",help="Freeze reviewed model architecture before new data")
    s=sub.add_parser("prepare",help="Convert one standard CSV/Parquet export to canonical telemetry")
    s.add_argument("--input",required=True);s.add_argument("--output",required=True);s.add_argument("--batch-id",type=int)
    s.add_argument("--truth-output",help="Optional separate simulator-label file (never passed to infer)")
    s=sub.add_parser("combine",help="Combine prepared telemetry OR truth files without joining them")
    s.add_argument("--inputs",nargs="+",required=True,help="Individual paths or quoted glob patterns")
    s.add_argument("--output",required=True);s.add_argument("--kind",choices=["telemetry","truth"],required=True)
    s=sub.add_parser("replay",help="Historical reviewed benchmark, reconstruct from raw telemetry")
    s.add_argument("--batch",type=int,required=True);s.add_argument("--run-id",required=True)
    s=sub.add_parser("infer",help="Predict without access to truth labels")
    s.add_argument("--input",required=True);s.add_argument("--run-id",required=True)
    s.add_argument("--complete",action="store_true",help="Explicitly attest all input batches ended")
    s.add_argument("--provenance",help="Independent run provenance CSV; required for later independent validation")
    s=sub.add_parser("validate",help="Evaluate previously frozen independent predictions with separate labels")
    s.add_argument("--run-id",required=True);s.add_argument("--truth",required=True)
    s=sub.add_parser("simulate",help="Replay saved prediction sequence to console")
    s.add_argument("--run-id",required=True);s.add_argument("--batch",type=int,required=True)
    s.add_argument("--speed",type=float,default=0,help="Simulated hours per real second; 0 = no delay")
    s.add_argument("--max-steps",type=int,default=0,help="0 = whole batch")
    args=p.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text(encoding="utf-8"));root=Path(cfg["output_dir"]).resolve()
    if args.action=="register":
        def register(stage):
            profile,_,_,_=identity(cfg)
            write_json(stage/"profile.json",profile)
        atomic_dir(root,register);print("Registered:",root/"profile.json");return
    if not (root/"profile.json").is_file():raise FileNotFoundError("Run register first")
    profile=load_json(root/"profile.json")
    profile_hash=hash_file(root/"profile.json")
    if args.action=="simulate":
        folder=run_folder(root,args.run_id);m=load_json(folder/"manifest.json")
        if m["profile_sha256"]!=profile_hash:raise ValueError("Profile mismatch")
        verify_hashes(folder,m["output_hashes"])
        data=pd.read_parquet(folder/"online_scores.parquet")
        g=data[data.batch.eq(args.batch)]
        if g.empty:raise ValueError("Batch absent from run")
        if not np.isfinite(args.speed) or args.speed<0 or args.max_steps<0:raise ValueError("Invalid speed/steps")
        if args.max_steps:g=g.head(args.max_steps)
        last=None
        for r in g.itertuples(index=False):
            if last is not None and args.speed:time.sleep((r.time_hr-last)/args.speed)
            # Only reveal the present row. Scores were calculated with causal
            # per-row features and causal persistence; no future scores shown.
            print(f"{m['mode']} BATCH {r.batch} | {r.time_hr:.1f} h | "
                  f"primary={'ALERT' if r.raw_dense__alert else 'normal' if r.raw_dense__eligible else 'unavailable'} | "
                  f"confirmation={r.confirmation__severity} | votes={r.confirmation__vote_count}",flush=True)
            last=r.time_hr
        return
    with threadpool_limits(limits=cfg["threads"]):
        bundle=load_bundle(cfg,profile)
        dt=profile["sample_interval_hr"];cols=profile["online_columns"]
        if args.action=="prepare":
            paths=[Path(args.output)]+([Path(args.truth_output)] if args.truth_output else [])
            if len({p.resolve() for p in paths})!=len(paths) or any(p.exists() for p in paths):
                raise FileExistsError("Output paths must be distinct and new")
            raw,truth=extract_input(read_table(args.input),bundle,args.batch_id)
            if args.truth_output and truth is None:raise ValueError("No two simulator fault label columns in export")
            write_table(args.output,raw)
            if args.truth_output:write_table(args.truth_output,truth)
            print("Prepared telemetry:",args.output);return
        if args.action=="combine":
            sources=[]
            for pattern in args.inputs:
                found=sorted(glob.glob(pattern))
                if not found:raise FileNotFoundError(pattern)
                sources.extend(found)
            if len({Path(k).resolve() for k in sources})!=len(sources):raise ValueError("Duplicate input file")
            combined=pd.concat([read_table(f) for f in sources],ignore_index=True)
            if args.kind=="telemetry":combined=canonical(combined,cols,dt)
            else:
                required={"batch","tick","fault_batch","fault_active"}
                if not required<=set(combined) or set(combined)-required-{"time_hr"}:
                    raise ValueError("Only truth label files may be combined as truth")
                if combined.duplicated(["batch","tick"]).any():raise ValueError("Duplicate truth keys")
                combined=combined.sort_values(["batch","tick"])
            write_table(args.output,combined);print("Combined:",args.output);return
        dest=run_folder(root,args.run_id)
        if args.action=="replay":
            meta=bundle["ctx"]["meta"];e=cfg["experiment"]
            t=meta.loc[meta.batch.eq(args.batch)]
            if t.empty or not t[f"split_{e}"].isin(["normal_test","cross_strategy_test","fault_test"]).all():
                raise ValueError("Choose a reviewed Experiment B held-out batch, never train/validation")
            raw=pd.read_parquet(bundle["ctx"]["base"]/"online/raw.parquet")
            raw=canonical(raw.loc[raw.batch.eq(args.batch)],cols,dt)
            truth=t[KEYS+["fault_active","fault_batch"]].sort_values(["batch","tick"]).reset_index(drop=True)
            atomic_dir(dest,lambda stage:write_prediction(stage,raw,bundle,"reviewed_replay",True,profile_hash,truth=truth))
        elif args.action=="infer":
            src_hash=hash_file(args.input);raw=canonical(read_table(args.input),cols,dt)
            if hash_file(args.input)!=src_hash:raise ValueError("Input changed while reading")
            prov=None
            if args.provenance:
                if not args.complete:raise ValueError("Independent validation requires explicitly completed runs")
                prov=verify_independent(raw,pd.read_csv(args.provenance,dtype={"seed":str}),bundle)
            mode="independent_prediction" if prov is not None else "unverified_inference"
            atomic_dir(dest,lambda stage:write_prediction(stage,raw,bundle,mode,args.complete,profile_hash,
                        source={"telemetry_sha256":src_hash},provenance=prov))
        else:
            prediction=load_json(dest/"manifest.json")
            if prediction["mode"]!="independent_prediction" or prediction["profile_sha256"]!=profile_hash:
                raise ValueError("Only registered independent predictions may enter confirmatory research validation")
            verify_hashes(dest,prediction["output_hashes"])
            def write_validation(stage):
                t_hash=hash_file(args.truth);truth=read_table(args.truth)
                if hash_file(args.truth)!=t_hash:raise ValueError("Truth changed while reading")
                wide=pd.read_parquet(dest/"online_scores.parquet")
                batch=pd.read_csv(dest/"retrospective.csv")
                prov=pd.read_csv(dest/"provenance.csv")
                reports,report=evaluate(wide,batch,truth,prov,profile)
                for name,df in reports.items():write_table(stage/(name+".csv"),df)
                write_json(stage/"acceptance_summary.json",report)
                write_json(stage/"manifest.json",{"phase":6,"mode":"independent_validation",
                    "profile_sha256":profile_hash,"prediction_manifest_sha256":hash_file(dest/"manifest.json"),
                    "truth_sha256":t_hash,"output_hashes":hashes(stage)})
            atomic_dir(dest/"validation",write_validation)
        print("Complete:",dest)

if __name__=="__main__":main()
