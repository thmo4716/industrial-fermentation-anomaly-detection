"""Pointwise frozen inference, causal state, and explicit end-of-batch assessment."""
import numpy as np
import pandas as pd
from src.monitoring.pipeline import KEYS, score
from src.monitoring.alerts import alarm_flags
from src.features.residual_features import apply_reference
from src.features.batch_features import build_batch
from src.features.domain_features import build_domain
from src.ml_monitoring.models import score_detector
from src.ensemble_monitoring.policy import apply_policy

def canonical(frame, columns, dt, strict=True):
    """No scaling/fitting, no resampling. Allow missing sensor values and time gaps."""
    needed=["batch","time_hr",*columns]
    if not set(needed)<=set(frame):
        raise ValueError(f"Missing telemetry columns: {sorted(set(needed)-set(frame))}")
    if strict and set(frame)-set(needed)-{"tick"}:
        raise ValueError("Telemetry must contain only canonical keys and online sensors; separate labels/metadata")
    if frame.empty or frame.columns.duplicated().any(): raise ValueError("Empty or duplicate-column telemetry")
    x=frame[needed].apply(pd.to_numeric,errors="raise").copy()
    if not np.isfinite(x[["batch","time_hr"]].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite telemetry keys")
    if not x.batch.eq(np.floor(x.batch)).all() or not x.batch.gt(0).all():
        raise ValueError("Batch IDs must be positive integers")
    tick=np.rint(x.time_hr.to_numpy(float)/dt)
    if not np.allclose(x.time_hr,tick*dt,rtol=0,atol=1e-7) or not (tick>=1).all():
        raise ValueError("Timestamp must be on frozen positive elapsed-time grid")
    if "tick" in frame and not np.array_equal(pd.to_numeric(frame.tick,errors="raise").to_numpy(),tick):
        raise ValueError("Supplied tick does not match elapsed time")
    x["tick"]=tick.astype("int64");x["batch"]=x.batch.astype("int64")
    if np.isinf(x[columns].to_numpy(dtype=float)).any():raise ValueError("Infinite sensor value; use missing for unavailable readings")
    if x.duplicated(["batch","tick"]).any():raise ValueError("Duplicate batch/tick")
    return x[KEYS+columns].sort_values(["batch","tick"]).reset_index(drop=True)

def extract_input(frame,bundle,batch_id=None):
    """Convert standard source-labeled CSV or canonical telemetry; drop extras deliberately."""
    feat=bundle["feature"]; columns=bundle["profile"]["online_columns"]
    mapping={feat["variables"][k]["source"]:k for k in columns}
    mapping.update({v:("time_hr" if k=="time" else k) for k,v in feat["metadata"].items()})
    x=frame.rename(columns=mapping).copy()
    if x.columns.duplicated().any():raise ValueError("Duplicate mapped columns")
    if batch_id is not None:
        if "batch" in x and x.batch.nunique(dropna=False)!=1:
            raise ValueError("--batch-id is for one source batch only")
        x["batch"]=batch_id
    raw=canonical(x,columns,bundle["profile"]["sample_interval_hr"],strict=False)
    truth=None
    if {"fault_active","fault_batch"}<=set(x):
        y=x[["batch","time_hr","fault_batch","fault_active"]].apply(pd.to_numeric,errors="raise")
        y["tick"]=np.rint(y.time_hr/bundle["profile"]["sample_interval_hr"]).astype("int64")
        truth=raw[KEYS].merge(y[["batch","tick","fault_batch","fault_active"]],on=["batch","tick"],validate="one_to_one")
    return raw,truth

def online(raw,bundle,explain=True):
    """Compute current-row scores using frozen fits and current elapsed-time reference only.

    All alarm states are causal and reset at gaps/boundaries. No end-of-batch
    features or label inputs are used; scoring a prefix yields the same prefix.
    """
    profile=bundle["profile"]; models=bundle["models"]; core=profile["core"]
    raw=canonical(raw,profile["online_columns"],profile["sample_interval_hr"])
    residual=apply_reference(raw,bundle["reference"],bundle["reference_columns"])
    if not residual[KEYS].equals(raw[KEYS]):raise ValueError("Reference alignment changed")
    wide=raw[KEYS].copy(); tables={}; contributions={}
    for key in (profile["config"]["primary"],*core,profile["config"]["recipe"]):
        model=models[key];f=raw if model["block"]=="raw" else residual
        if key in bundle["estimators"]:
            scores,parts=score_detector(f,bundle["estimators"][key],model)
        else:
            scores,parts=score(f,bundle["reference"],model)
        flags=alarm_flags(f,scores,model["alarm"]["thresholds"],model["alarm"]["persistence"])
        table=pd.concat([raw[KEYS],scores,flags],axis=1)
        tables[key]=table
        ratio=(scores/pd.Series(model["alarm"]["thresholds"])).max(axis=1,skipna=False)
        for col in flags:wide[f"{key}__{col}"]=flags[col]
        for stat in scores:wide[f"{key}__score_{stat}"]=scores[stat]
        wide[f"{key}__ratio"]=ratio.where(flags.eligible)
        if explain: contributions[key]=parts
    flags=apply_policy(wide,core,bundle["refs"],profile["confirmation_policy"],profile["alarm"])
    for col in flags:wide[f"confirmation__{col}"]=flags[col]
    diagnostics=diagnose(raw,residual,wide,tables,contributions,bundle) if explain else (pd.DataFrame(),pd.DataFrame())
    return wide,diagnostics

def diagnose(raw,residual,wide,tables,parts,bundle):
    cfg=bundle["profile"]["config"]; core=bundle["profile"]["core"]; top=cfg["explain_top_k"]
    primary=cfg["primary"]
    rows=[]; context=[]
    transitions=[("primary","warning_start",wide[f"{primary}__episode_start"],[primary]),
                 ("confirmation","warning_start",wide.confirmation__episode_start,core),
                 ("confirmation","critical_start",wide.confirmation__critical_start,core)]
    ref=bundle["reference"].set_index("tick")
    # Precompute local SVM score-drop sensitivities only for ensemble transition
    # rows. Replacement uses the frozen feature training center, no refitting.
    indices=np.flatnonzero((wide.confirmation__episode_start|wide.confirmation__critical_start).to_numpy())
    svm="native_svm"; m=bundle["models"][svm]; sensitivity=None
    if len(indices):
        f=residual.iloc[indices].reset_index(drop=True)
        original=tables[svm].anomaly_score.iloc[indices].to_numpy()
        changes={}
        for feature,center in zip(m["features"],m["center"]):
            revised=f.copy();revised[feature]=center
            s,_=score_detector(revised,bundle["estimators"][svm],m)
            changes[feature]=original-s.anomaly_score.to_numpy()
        sensitivity=pd.DataFrame(changes,index=indices)
    for channel,transition,flag,detectors in transitions:
        for i in np.flatnonzero(flag.to_numpy()):
            info={**raw.loc[i,KEYS].to_dict(),"channel":channel,"transition":transition}
            for key in detectors:
                contrib=parts[key]
                if key==svm and sensitivity is not None:contrib={"anomaly_score":sensitivity}
                for stat,table in contrib.items():
                    method="local_training_center_replacement_not_additive" if key==svm else "exact_additive_score_component"
                    v=table.loc[i].dropna()
                    for rank,feature in enumerate(v.abs().sort_values(ascending=False,kind="stable").index[:top],1):
                        rows.append({**info,"detector":key,"statistic":stat,"rank":rank,"feature":feature,
                                     "value":float(v[feature]),"full_sum":float(v.sum()) if key!=svm else np.nan,
                                     "interpretation":method})
            # Physical golden batch context for this time, independent of attribution.
            zcols=[c+"__z" for c in bundle["reference_columns"] if c+"__z" in residual]
            v=residual.loc[i,zcols].dropna()
            for rank,col in enumerate(v.abs().sort_values(ascending=False,kind="stable").index[:top],1):
                k=col.removesuffix("__z");tick=int(raw.tick.iloc[i])
                context.append({**info,"feature":k,"rank":rank,"reference_z":float(v[col]),"actual":float(raw.loc[i,k]),
                                "reference_median":float(ref.loc[tick,k+"__median"]),
                                "reference_scale":float(ref.loc[tick,k+"__scale"])})
    keys=KEYS+["channel","transition"]
    return (pd.DataFrame(rows,columns=keys+["detector","statistic","rank","feature","value","full_sum","interpretation"]),
            pd.DataFrame(context,columns=keys+["feature","rank","reference_z","actual","reference_median","reference_scale"]))

def completed_batches(raw,bundle,complete):
    """No retrospective decision until an operator explicitly declares completion.

    Gapped/incomplete telemetry is unavailable rather than silently aggregating
    partial data. The frozen nominal totals and elapsed duration are reproduced.
    """
    profile=bundle["profile"];dt=profile["sample_interval_hr"];cols=profile["online_columns"]
    raw=canonical(raw,cols,dt)
    model=bundle["models"]["batch_pca"]
    rows=[]; contributions=[]
    for b,g in raw.groupby("batch",sort=True):
        g=g.reset_index(drop=True)
        valid=(complete and g.tick.iloc[0]==1 and g.tick.diff().dropna().eq(1).all()
               and np.isfinite(g[cols].to_numpy(float)).all())
        item={"batch":int(b),"final_tick":int(g.tick.iloc[-1]),"complete":bool(complete),"eligible":False,
              "alert":False,"t2":np.nan,"spe":np.nan,"status":"not_complete" if not complete else "incomplete_telemetry"}
        if valid:
            residual=apply_reference(g,bundle["reference"],bundle["reference_columns"])
            batch,_,_=build_batch(g,cols,residual,dt)
            domain=build_domain(g,dt,{"enable_provisional_unit_features":False})
            totals=domain.groupby("batch",as_index=False).last()
            total=[c for c in totals if c.endswith("__cumulative_nominal_l")]
            batch=batch.merge(totals[["batch"]+total],on="batch",validate="one_to_one")
            s,parts=score(batch,bundle["reference"],model)
            flags=alarm_flags(batch,s,model["alarm"]["thresholds"],model["alarm"]["persistence"],batch_model=True)
            ok=bool(flags.eligible.iloc[0]);flag=bool(flags.alert.iloc[0])
            item.update(eligible=ok,alert=flag,t2=float(s.t2.iloc[0]),spe=float(s.spe.iloc[0]),
                        status=("flagged" if flag else "not_flagged") if ok else "unavailable_features")
            if ok:
                for stat,table in parts.items():
                    v=table.iloc[0].dropna()
                    for rank,k in enumerate(v.abs().sort_values(ascending=False,kind="stable").index[:profile["config"]["explain_top_k"]],1):
                        contributions.append({"batch":int(b),"statistic":stat,"rank":rank,"feature":k,"value":float(v[k])})
        rows.append(item)
    return pd.DataFrame(rows),pd.DataFrame(contributions,columns=["batch","statistic","rank","feature","value"])
