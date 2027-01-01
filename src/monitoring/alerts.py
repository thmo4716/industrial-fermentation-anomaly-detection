"""Causal persistence and joint empirical threshold calibration."""
import numpy as np
import pandas as pd

def alarm_flags(keys, scores, thresholds, persistence=1, batch_model=False):
    if int(persistence)!=persistence or persistence<1:
        raise ValueError("Persistence must be a positive integer")
    if not scores.index.equals(keys.index):
        raise ValueError("Score and key index mismatch")
    if len(keys)==0:
        return pd.DataFrame(index=keys.index,columns=["eligible","exceedance","alert","episode_start"],dtype=bool)
    a=scores[list(thresholds)].to_numpy(dtype=float)
    valid=np.isfinite(a).all(axis=1)
    limit=np.array(list(thresholds.values()),dtype=float)
    if not np.isfinite(limit).all():raise ValueError("Nonfinite thresholds")
    candidate=valid & (a>limit).any(axis=1)
    b=keys.batch.to_numpy()
    if batch_model:
        return pd.DataFrame({"eligible":valid,"exceedance":candidate,
                             "alert":candidate,"episode_start":candidate},index=keys.index)
    tick=keys.tick.to_numpy()
    boundary=np.r_[True,(b[1:]!=b[:-1])|(tick[1:]!=tick[:-1]+1)]
    # Run length, reset at batch changes, gaps and unsupported/non-exceeding rows.
    i=np.arange(len(keys))
    stop=np.maximum.accumulate(np.where(~candidate,i,np.where(boundary,i-1,-1)))
    alert=candidate & (i-stop>=persistence)
    start=alert & (boundary | ~np.r_[False,alert[:-1]])
    return pd.DataFrame({"eligible":valid,"exceedance":candidate,"alert":alert,
                         "episode_start":start},index=keys.index)

def metrics(keys, flags, dt, batch_model=False):
    n=int(flags.eligible.sum()); a=int(flags.alert.sum())
    ep=int(flags.episode_start.sum())
    n_batches=int(keys.batch.nunique())
    eligible_batch=int(keys.loc[flags.eligible,"batch"].nunique())
    flagged=int(keys.loc[flags.alert,"batch"].nunique())
    hours=n*dt if not batch_model else None
    return {"total_rows":len(keys),"eligible_rows":n,"coverage":n/len(keys) if len(keys) else None,
            "alert_rows":a,"alert_row_fraction":a/n if n else None,
            "episodes":ep,"monitored_hours":hours,
            "episodes_per_100h":100*ep/hours if hours else None,
            "total_batches":n_batches,"eligible_batches":eligible_batch,"flagged_batches":flagged,
            "flagged_batch_fraction":flagged/eligible_batch if eligible_batch else None}

def calibrate(keys,scores,cfg,dt,batch_model=False,min_threshold=0.):
    """Choose first common quantile meeting predeclared budgets on normal validation.
    
    T²/SPE use distinct empirical thresholds but common quantile and OR logic.
    No fault data are used for choosing thresholds.
    """
    eligible=scores[np.isfinite(scores.to_numpy(dtype=float)).all(axis=1)]
    if eligible.empty:raise ValueError("No scorable validation observations")
    grid=cfg["batch_quantiles" if batch_model else "online_quantiles"]
    if sorted(set(grid))!=grid or min(grid)<0 or max(grid)!=1:
        raise ValueError("Quantile grid must be ordered, unique and end at 1")
    persistence=1 if batch_model else cfg["persistence_samples"]
    records=[]; chosen=None
    for q in grid:
        thresholds={c:max(float(np.quantile(eligible[c],q,method="higher")),float(cfg["numeric_floor"]),float(min_threshold)) for c in scores}
        f=alarm_flags(keys,scores,thresholds,persistence,batch_model)
        m=metrics(keys,f,dt,batch_model)
        if batch_model:
            passed=m["flagged_batch_fraction"]<=cfg["max_alert_batch_fraction"]
        else:
            passed=(m["episodes_per_100h"]<=cfg["max_episodes_per_100h"] and m["alert_row_fraction"]<=cfg["max_alert_row_fraction"])
        if passed and chosen is None:chosen={"quantile":float(q),"thresholds":thresholds,"persistence":int(persistence)}
        records.append({"quantile":q,**{f"limit_{k}":v for k,v in thresholds.items()},**m,"passes_budget":passed})
    if chosen is None:raise ValueError("No admissible validation threshold")
    report=pd.DataFrame(records)
    report["selected"]=report["quantile"].eq(chosen["quantile"])
    return chosen,report
