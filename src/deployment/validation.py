"""Independent-cohort controls, label-locked evaluation, and descriptive batch-bootstrap intervals."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from src.monitoring.pipeline import KEYS,hash_file
from src.monitoring.evaluation import event_summary,groups_summary
from src.ml_monitoring.reporting import aggregate_model
from src.monitoring.alerts import metrics

PROVENANCE=["batch","simulation_run_id","seed","operating_strategy","source_export","independence_attested"]

def batch_fingerprint(g,columns):
    # Omit batch ID; canonical order and little-endian float64. Round at a fixed
    # precision to catch harmless CSV serialization differences.
    x=g.sort_values("tick")[["tick",*columns]].to_numpy(dtype=float,copy=True)
    x=np.round(x,10);x[x==0]=0.;x[np.isnan(x)]=np.nan
    return hashlib.sha256(x.astype("<f8").tobytes()).hexdigest()

def verify_independent(raw,provenance,bundle):
    if not raw.groupby("batch").tick.first().eq(1).all() or not raw.groupby("batch").tick.diff().dropna().eq(1).all():
        raise ValueError("Independent validation requires complete time grids starting at tick 1; represent missing readings as NaN")
    p=provenance.copy()
    if set(p)!=set(PROVENANCE) or p.empty:raise ValueError("Use provided independent_provenance template")
    p=p[PROVENANCE]
    if p.isna().any().any():raise ValueError("Complete every provenance field")
    batch=pd.to_numeric(p.batch,errors="raise")
    if not np.isfinite(batch).all() or not batch.eq(np.floor(batch)).all():
        raise ValueError("Invalid provenance batch ID")
    p["batch"]=batch.astype("int64")
    if p.batch.duplicated().any() or set(p.batch)!=set(raw.batch):
        raise ValueError("Exactly one provenance row per incoming batch")
    for c in ("simulation_run_id","seed","operating_strategy","source_export"):
        p[c]=p[c].astype(str).str.strip()
        if p[c].eq("").any():raise ValueError(f"Blank provenance {c}")
    if p.simulation_run_id.duplicated().any() or p.seed.duplicated().any():
        raise ValueError("Independent runs need unique run IDs and fresh unique seeds")
    if not p.independence_attested.astype(str).str.lower().str.strip().isin(["true","1","yes"]).all():
        raise ValueError("Attest that these runs, seeds and scenarios are newly generated and uninspected")
    if not set(p.operating_strategy)<=set(bundle["profile"]["config"]["validation"]["required_normal_strategies"]):
        raise ValueError("Unknown strategy; independent cohort must match registered operating scope")
    cols=bundle["profile"]["online_columns"]
    old=pd.read_parquet(bundle["ctx"]["base"]/"online/raw.parquet",columns=KEYS+cols)
    if set(raw.batch)&set(old.batch):raise ValueError("Independent IDs overlap historical 100 runs; use new IDs")
    seen={batch_fingerprint(g,cols) for _,g in old.groupby("batch")}
    fingerprints=[]
    for _,g in raw.groupby("batch"):
        h=batch_fingerprint(g,cols)
        if h in seen:raise ValueError("Duplicate historical or incoming telemetry trajectory, even with a new batch ID")
        # Also detect matching prefixes of >=10 rows, e.g. a truncated copy
        # of a historical run. Not an exhaustive detector of correlated reuse.
        for _,known in old.groupby("batch"):
            n=min(len(g),len(known))
            if n>=10 and np.array_equal(g.tick.to_numpy()[:n],known.tick.to_numpy()[:n]):
                if np.allclose(g[cols].to_numpy(float)[:n],known[cols].to_numpy(float)[:n],
                               rtol=1e-10,atol=1e-10,equal_nan=True):
                    raise ValueError("Incoming run duplicates historical telemetry prefix")
        seen.add(h);fingerprints.append((int(g.batch.iloc[0]),h))
    p=p.merge(pd.DataFrame(fingerprints,columns=["batch","telemetry_sha256"]),on="batch",validate="one_to_one")
    p["source_sha256"]=[hash_file(Path(path)) for path in p.source_export]
    return p.sort_values("batch").reset_index(drop=True)

def attach_truth(raw,truth,provenance,dt):
    required={"batch","tick","fault_batch","fault_active"}
    if not required<=set(truth) or set(truth)-required-{"time_hr"}:
        raise ValueError("Truth file must contain batch,tick,fault_batch,fault_active (optional time_hr)")
    t=truth.copy()
    for col in t:t[col]=pd.to_numeric(t[col],errors="raise")
    if not np.isfinite(t.to_numpy(dtype=float)).all() or not t.fault_batch.isin([0,1]).all() or not t.fault_active.isin([0,1]).all():
        raise ValueError("Invalid binary labels or keys")
    for c in ("batch","tick"):
        if not t[c].eq(np.floor(t[c])).all():raise ValueError("Noninteger truth keys")
    if "time_hr" in t and not np.allclose(t.time_hr,t.tick*dt,rtol=0,atol=1e-7):
        raise ValueError("Truth time mismatch")
    if t.duplicated(["batch","tick"]).any():raise ValueError("Duplicate truth keys")
    y=raw[KEYS].merge(t[list(required)],on=["batch","tick"],how="outer",indicator=True,validate="one_to_one")
    if not y._merge.eq("both").all():raise ValueError("Truth keys must match predictions exactly")
    y=y.drop(columns="_merge").sort_values(["batch","tick"]).reset_index(drop=True)
    y[["fault_batch","fault_active"]]=y[["fault_batch","fault_active"]].astype("int64")
    if not y.groupby("batch").fault_batch.nunique().eq(1).all() or not y.groupby("batch").fault_active.max().equals(y.groupby("batch").fault_batch.first()):
        raise ValueError("Batch designation and active fault windows disagree")
    y=y.merge(provenance[["batch","operating_strategy"]],on="batch",validate="many_to_one")
    y["split"]=np.where(y.fault_batch.eq(1),"fault_test","normal_test")
    y["group"]=y.operating_strategy
    return y

def view_channel(wide,labels,prefix):
    f=labels.copy()
    for c in ("eligible","alert","episode_start"):
        f[c]=wide[f"{prefix}__{c}"].to_numpy()
    return f

def cluster_ci(numerators,denominators,replicates,seed):
    """Resample whole batch clusters, not repeated time rows/windows."""
    num=np.asarray(numerators,float);den=np.asarray(denominators,float)
    if len(num)<2 or den.sum()<=0:return (np.nan,np.nan)
    rng=np.random.default_rng(seed)
    ix=rng.integers(0,len(num),size=(replicates,len(num)))
    a=num[ix].sum(axis=1);b=den[ix].sum(axis=1)
    ratio=a[b>0]/b[b>0]
    if not len(ratio):return (np.nan,np.nan)
    return tuple(np.quantile(ratio,[.025,.975]))

def evaluate(wide,batch,truth,provenance,profile):
    dt=profile["sample_interval_hr"];cfg=profile["config"];v=cfg["validation"]
    labels=attach_truth(wide,truth,provenance,dt)
    if not labels[KEYS].equals(wide[KEYS].reset_index(drop=True)):
        # Same values but pandas integer dtype differences should not affect alignment.
        pd.testing.assert_frame_equal(labels[KEYS],wide[KEYS],check_dtype=False,check_exact=True)
    n=labels.loc[labels.fault_batch.eq(0)]
    f=labels.loc[labels.fault_batch.eq(1)]
    if n.empty or f.empty:raise ValueError("Independent labelled cohort requires both normal and fault-designated batches")
    normal_counts=n.groupby("group").batch.nunique()
    cohort=(n.batch.nunique()>=v["minimum_normal_batches"] and f.batch.nunique()>=v["minimum_fault_batches"] and
            all(normal_counts.get(k,0)>=v["minimum_normal_batches_per_strategy"] for k in v["required_normal_strategies"]))
    channels={cfg["primary"]:view_channel(wide,labels,cfg["primary"]),
              cfg["confirmation"]:view_channel(wide,labels,"confirmation"),
              cfg["recipe"]:view_channel(wide,labels,cfg["recipe"])}
    common=channels[cfg["primary"]].eligible & channels[cfg["confirmation"]].eligible
    summaries=[];groups=[];events=[];intervals=[];gates=[]
    for name,s in channels.items():
        for support in ("own","joint") if name!=cfg["recipe"] else ("own",):
            a=s.copy()
            if support=="joint":
                a["eligible"]=common
                for col in ("alert","episode_start"):a[col]=a[col]&common
            m=aggregate_model(a,dt,False,True)
            summaries.append({"candidate":name,"support":support,**m})
            g=pd.DataFrame(groups_summary(a,dt)).assign(candidate=name,support=support)
            groups.append(g)
            ev=event_summary(a,dt)
            events.append(ev.assign(candidate=name,support=support))
            if support!="own" or name==cfg["recipe"]:continue
            target=v["minimum_primary_new_event_fraction"] if name==cfg["primary"] else v["minimum_confirmation_new_event_fraction"]
            def budget(coverage,rate,fraction):
                return pd.notna(rate) and pd.notna(fraction) and coverage>=v["minimum_coverage"] and rate<=v["max_normal_episodes_per_100h"] and fraction<=v["max_normal_alert_row_fraction"]
            normal_ok=budget(m["normal_coverage"],m["normal_episodes_per_100h"],m["normal_alert_row_fraction"])
            by=g.loc[g.split.eq("normal_test")]
            strategy_ok=(all(k in set(by.group) for k in v["required_normal_strategies"]) and
                         all(budget(r.coverage,r.episodes_per_100h,r.alert_row_fraction) for r in by.itertuples()))
            new_fraction=m["new_episode_events"]/m["total_events"] if m["total_events"] else 0
            gates.append({"candidate":name,"cohort_size_pass":bool(cohort),"normal_budget_pass":bool(normal_ok),
                          "strategy_budget_pass":bool(strategy_ok),"fault_coverage_pass":bool(m["fault_coverage"]>=v["minimum_coverage"]),
                          "new_event_fraction":new_fraction,"new_event_pass":bool(new_fraction>=target),
                          "research_gate_pass":bool(cohort and normal_ok and (strategy_ok or not v["enforce_strategy_budgets"])
                                                   and m["fault_coverage"]>=v["minimum_coverage"] and new_fraction>=target)})
            nb=a[a.fault_batch.eq(0)].groupby("batch").agg(episodes=("episode_start","sum"),eligible=("eligible","sum"),alerts=("alert","sum"))
            for measure,num,den,factor in [("normal_episodes_per_100h",nb.episodes,nb.eligible*dt,100),("normal_alert_row_fraction",nb.alerts,nb.eligible,1)]:
                lo,hi=cluster_ci(num,den,v["bootstrap_replicates"],v["bootstrap_seed"])
                intervals.append({"candidate":name,"metric":measure,"lower":lo*factor,"upper":hi*factor,"clusters":len(nb)})
            if len(ev):
                fb=ev.groupby("batch").agg(new=("new_episode_within_event","sum"),total=("event_id","size"))
                lo,hi=cluster_ci(fb.new,fb.total,v["bootstrap_replicates"],v["bootstrap_seed"])
                intervals.append({"candidate":name,"metric":"new_event_fraction","lower":lo,"upper":hi,"clusters":len(fb)})
    # Independent explicit completed-batch assessment only.
    b=batch.merge(labels[["batch","fault_batch","split","group"]].drop_duplicates(),on="batch",validate="one_to_one")
    b["episode_start"]=b.alert
    bm=aggregate_model(b,dt,True,False)
    normal_covered=bm["normal_coverage"];fault_covered=bm["fault_coverage"]
    normal_total=bm["normal_total_batches"];fault_total=bm["fault_total_batches"]
    nf=bm["normal_flagged_batches"]/normal_total; ff=bm["fault_flagged_batches"]/fault_total
    batch_gate=bool(cohort and normal_covered>=v["minimum_coverage"] and fault_covered>=v["minimum_coverage"]
                    and nf<=v["maximum_batch_normal_flag_fraction"] and ff>=v["minimum_batch_fault_flag_fraction"])
    report={"status":"independent_cohort_research_evaluation","cohort_size_pass":bool(cohort),
        "normal_batches":int(n.batch.nunique()),"fault_batches":int(f.batch.nunique()),
        "normal_batches_by_strategy":{str(k):int(x) for k,x in normal_counts.items()},
        "retrospective_gate_pass":batch_gate,"retrospective_normal_flag_fraction_all":nf,
        "retrospective_fault_flag_fraction_all":ff,
        "warning":"Independence is attested and checked for obvious reuse, not proven; these research gates do not qualify plant control or product release."}
    return {"benchmark_summary":pd.DataFrame(summaries),"group_metrics":pd.concat(groups,ignore_index=True),
            "event_metrics":pd.concat(events,ignore_index=True),"cluster_bootstrap_ci":pd.DataFrame(intervals),
            "acceptance_report":pd.DataFrame(gates),"retrospective_summary":pd.DataFrame([bm])},report
