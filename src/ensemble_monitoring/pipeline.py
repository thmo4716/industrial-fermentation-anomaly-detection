"""Phase 5 read-only predecessor pipeline: calibrate on normal validation, benchmark once."""
import argparse
from pathlib import Path
import shutil
import tempfile
import platform
import numpy as np
import pandas as pd
import yaml
from threadpoolctl import threadpool_limits
from src.monitoring.pipeline import load_json,write_json,hash_file,publish,KEYS
from src.monitoring.alerts import metrics
from .inputs import context, read_frame, META
from .policy import calibrate, apply_policy, rank_reference, passes
from .reporting import compose,single,compare,alarm_episodes
from .explain import explain

def code_hashes():
    return {p.name:hash_file(p) for p in sorted(Path(__file__).parent.glob("*.py"))}

def runtime():
    return {"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__}

def add_id(df,e):
    return df.assign(experiment=e)[["experiment"]+list(df.columns)]

def score_policies(frame,core,refs,policies,alarm):
    return {name:compose(frame,apply_policy(frame,core,refs,p,alarm)) for name,p in policies.items()}

def write_frame(path,df):
    df.to_csv(path,index=False)

def calibrate_all(cfg,ctx,out):
    summaries=[]; grids=[]; frozen={}
    for e in cfg["experiments"]:
        print(f"Calibrating {e} from frozen normal training/validation scores",flush=True)
        frame,models=read_frame(ctx,e,True)
        train=frame.loc[frame.split.eq("train")].reset_index(drop=True)
        val=frame.loc[frame.split.eq("validation")].reset_index(drop=True)
        if train.empty or train.fault_batch.ne(0).any() or train.fault_active.ne(0).any():
            raise ValueError("Rank references require normal train only")
        refs={key:rank_reference(train[f"{key}__ratio"],cfg["calibration"]["min_training_rows"]) for key in cfg["core"]}
        policies,grid=calibrate(val,cfg["core"],refs,cfg["calibration"],cfg["alarm"],ctx["dt"])
        folder=out/e; folder.mkdir()
        np.savez_compressed(folder/"rank_references.npz",**refs)
        write_json(folder/"policies.json",policies)
        grid=add_id(grid,e);write_frame(folder/"calibration_grid.csv",grid);grids.append(grid)
        models_scored={key:single(val,key) for key in ctx["active"]}
        ensemble=score_policies(val,cfg["core"],refs,policies,cfg["alarm"])
        models_scored.update(ensemble)
        for key,s in models_scored.items():
            m=metrics(s,s,ctx["dt"])
            summaries.append({"experiment":e,"candidate":key,"kind":"ensemble" if key in ensemble else "single",
                              **m,"passes_budget":passes(m,cfg["calibration"])})
        val.to_parquet(folder/"validation_component_scores.parquet",index=False,compression="zstd")
        for key,s in ensemble.items():
            dest=folder/key;dest.mkdir()
            s.to_parquet(dest/"validation_scores.parquet",index=False,compression="zstd")
            write_frame(dest/"validation_alarm_episodes.csv",alarm_episodes(s,ctx["dt"]))
        frozen[e]={"train_batches":sorted(map(int,train.batch.unique())),
                   "validation_batches":sorted(map(int,val.batch.unique())),
                   "policies":list(policies),"rank_reference_rows":{k:len(v) for k,v in refs.items()},
                   "infeasible_policies":sorted({"vote_or","vote_majority","vote_and","rank_fusion"}-set(policies))}
    write_frame(out/"validation_summary.csv",pd.DataFrame(summaries))
    write_frame(out/"calibration_grid.csv",pd.concat(grids,ignore_index=True))
    # Freeze all generated development evidence and configuration; evaluation only reads it.
    generated={str(p.relative_to(out).as_posix()):hash_file(p) for p in out.rglob("*") if p.is_file()}
    if context(cfg)["hashes"]!=ctx["hashes"]:
        raise ValueError("Predecessor changed during calibration")
    write_json(out/"manifest.json",{"phase":5,"mode":"normal_validation_calibration",
               "config":cfg,"sample_interval_hr":ctx["dt"],"runtime":runtime(),"code_hashes":code_hashes(),
               "input_hashes":ctx["hashes"],"active_models":ctx["active"],"optional_models_skipped":ctx["skipped"],
               "experiments":frozen,"generated_hashes":generated,
               "warning":"Phase 3/4 benchmark was already reviewed before Phase 5 candidate design. No blind test claim."})

def benchmark(cfg,ctx,root,out):
    frozen=load_json(root/"manifest.json")
    if frozen["phase"]!=5 or frozen["config"]!=cfg or frozen["input_hashes"]!=ctx["hashes"]:
        raise ValueError("Phase 5 config or frozen predecessor artifacts changed")
    if frozen["code_hashes"]!=code_hashes() or frozen["runtime"]!=runtime():
        raise ValueError("Restore the Phase 5 calibration source/runtime")
    for rel,h in frozen["generated_hashes"].items():
        if hash_file(root/rel)!=h: raise ValueError(f"Frozen Phase 5 development artifact changed: {rel}")
    if frozen["active_models"]!=ctx["active"]: raise ValueError("Active detector contract changed")
    outputs={n:[] for n in ("benchmark_summary","joint_support_summary","group_metrics","event_metrics",
                            "event_complementarity","unique_events","selection_report","alarm_episodes",
                            "severity_summary","transition_evidence","feature_contributions","reference_diagnostics")}
    validation=pd.read_csv(root/"validation_summary.csv")
    for e in cfg["experiments"]:
        print(f"Evaluating {e} on previously inspected benchmark",flush=True)
        frame,models=read_frame(ctx,e,False)
        fitinfo=frozen["experiments"][e]
        if set(frame.batch)&(set(fitinfo["train_batches"])|set(fitinfo["validation_batches"])):
            raise ValueError("Held-out batches overlap train/validation")
        with np.load(root/e/"rank_references.npz",allow_pickle=False) as file:
            refs={k:file[k] for k in cfg["core"]}
        policies=load_json(root/e/"policies.json")
        if set(policies)!=set(fitinfo["policies"]): raise ValueError("Policy mismatch")
        folder=out/e;folder.mkdir()
        frame.to_parquet(folder/"component_scores.parquet",index=False,compression="zstd")
        ensemble=score_policies(frame,cfg["core"],refs,policies,cfg["alarm"])
        scored={key:single(frame,key) for key in ctx["active"]}
        scored.update(ensemble)
        val=validation.loc[validation.experiment.eq(e)]
        results=compare(scored,cfg["selection"],val,ctx["dt"])
        for name,df in zip(list(outputs)[:7],results):
            outputs[name].append(add_id(df,e))
        for key,s in ensemble.items():
            dest=folder/key;dest.mkdir()
            # Recipe conformance is separate diagnostic, never an input to voting/budget.
            if "recipe" in ctx["active"]:
                s["recipe_eligible"]=frame.recipe__eligible
                s["recipe_alert"]=frame.recipe__alert
            s.to_parquet(dest/"scores.parquet",index=False,compression="zstd")
            ep=alarm_episodes(s,ctx["dt"]).assign(policy=key)
            write_frame(dest/"alarm_episodes.csv",ep)
            outputs["alarm_episodes"].append(add_id(ep,e))
            severity=s.groupby(["split","group","severity"],dropna=False).size().rename("rows").reset_index()
            outputs["severity_summary"].append(add_id(severity.assign(policy=key),e))
        diag=explain(ctx,e,frame,models,ensemble,cfg)
        for name,df in zip(("transition_evidence","feature_contributions","reference_diagnostics"),diag):
            outputs[name].append(add_id(df,e))
    for name,frames in outputs.items():
        if frames:
            write_frame(out/(name+".csv"),pd.concat(frames,ignore_index=True))
        else:
            # No feasible ensemble is a valid result; comparator selection still produced.
            write_frame(out/(name+".csv"),pd.DataFrame(columns=["experiment","policy"]))
    # Keep completed-batch assessment separate; original Phase 4 scores, no tuning.
    b=pd.read_csv(ctx["paths"][4]/"evaluation/benchmark_summary.csv")
    batch=b.loc[b.model.eq("batch_pca")|b.model.str.endswith("__batch")]
    write_frame(out/"retrospective_benchmark.csv",batch)
    sel=pd.read_csv(out/"selection_report.csv")
    preferred=sel.loc[sel.experiment.eq(cfg["preferred_experiment"]) & sel.research_lead]
    lead=None if preferred.empty else str(preferred.candidate.iloc[0])
    write_json(out/"research_recommendation.json",{"preferred_experiment":cfg["preferred_experiment"],
        "research_lead":lead,"retrospective_candidate":"batch_pca","status":"exploratory_only",
        "reason":"Ranked qualified candidates by new onsets on shared support, then lower normal alarm frequency; selection uses a previously viewed benchmark.",
        "required_next_step":"Lock the chosen policy and test on new independent simulated batches; do not recalibrate using the benchmark."})
    if context(cfg)["hashes"]!=ctx["hashes"]: raise ValueError("Predecessor artifacts changed during evaluation")
    write_json(out/"manifest.json",{"phase":5,"mode":"frozen_research_benchmark",
        "fit_manifest_sha256":hash_file(root/"manifest.json"),"runtime":runtime(),"code_hashes":code_hashes(),
        "warning":"Previously reviewed Phase 3/4 benchmark; result is an exploratory shortlist, not independent validation.",
        "output_hashes":{str(p.relative_to(out).as_posix()):hash_file(p) for p in out.rglob("*") if p.is_file()}})

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["calibrate","evaluate"])
    p.add_argument("--config",default="config/ensemble_monitoring.yaml")
    args=p.parse_args()
    cfg=yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    root=Path(cfg["output_dir"]).resolve()
    if root.name!="phase5" or root.parent.name!="models":
        raise ValueError("Output must end in models/phase5")
    if root in {Path(cfg[k]).resolve() for k in ("phase2_dir","phase3_dir","phase4_dir")}:
        raise ValueError("Refusing to modify previous phase")
    dest=root if args.action=="calibrate" else root/"evaluation"
    if dest.exists():
        raise FileExistsError(f"{dest} already exists; preserve frozen results; no overwrite")
    if args.action=="evaluate" and not (root/"manifest.json").is_file():
        raise FileNotFoundError("Run calibrate and review validation results first")
    ctx=context(cfg)
    dest.parent.mkdir(parents=True,exist_ok=True)
    stage=Path(tempfile.mkdtemp(prefix=".phase5-staging-",dir=dest.parent))
    try:
        with threadpool_limits(limits=cfg["threads"]):
            if args.action=="calibrate": calibrate_all(cfg,ctx,stage)
            else: benchmark(cfg,ctx,root,stage)
        publish(stage,dest)
    finally:
        if stage.exists(): shutil.rmtree(stage)
    print("Complete:",dest)

if __name__=="__main__":
    main()
