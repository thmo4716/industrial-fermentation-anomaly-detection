"""Research benchmark, support-matched comparisons and alarm episode audit."""
from itertools import combinations
import numpy as np
import pandas as pd
from src.monitoring.alerts import metrics
from src.monitoring.evaluation import groups_summary, event_summary
from src.ml_monitoring.reporting import aggregate_model
from .policy import passes
from .inputs import META
from src.monitoring.pipeline import KEYS

def single(frame, key):
    out=frame[KEYS+META].copy()
    for c in ("eligible","alert","episode_start"):
        out[c]=frame[f"{key}__{c}"]
    return out

def compose(frame, flags):
    return pd.concat([frame[KEYS+META],flags],axis=1)

def restrict(scored, common):
    out=scored.copy()
    out["eligible"]=common
    for flag in ("alert","episode_start"):
        out[flag]=out[flag]&common
    return out

def normal_metrics(scored,dt):
    n=scored.loc[scored.split.ne("fault_test")]
    return metrics(n,n,dt)

def compare(scored, cfg, validation, dt):
    """Original alerts and episode starts retained on jointly eligible grid."""
    rankable=[k for k in scored if k not in cfg["exclude"]]
    common=np.logical_and.reduce([scored[k].eligible.to_numpy() for k in rankable])
    own_rows=[]; joint_rows=[]; group_rows=[]; events=[]; all_events=[]
    for name,s in scored.items():
        own=aggregate_model(s,dt,False,True)
        own_rows.append({"candidate":name,**own})
        for r in groups_summary(s,dt).to_dict("records"):
            group_rows.append({"candidate":name,"support":"own",**r})
        ev=event_summary(s,dt)
        all_events.append(ev.assign(candidate=name,support="own"))
        if name not in rankable: continue
        j=restrict(s,common)
        joint=aggregate_model(j,dt,False,True)
        joint_rows.append({"candidate":name,**joint})
        for r in groups_summary(j,dt).to_dict("records"):
            group_rows.append({"candidate":name,"support":"joint",**r})
        events.append(event_summary(j,dt).assign(candidate=name,support="joint"))
    own=pd.DataFrame(own_rows); joint=pd.DataFrame(joint_rows)
    selected=joint[["candidate","normal_coverage","new_episode_events","detected_events","total_events",
                    "scorable_events","median_latency_detected_hr","normal_episodes_per_100h",
                    "normal_alert_row_fraction","fault_coverage"]].merge(
        own[["candidate","normal_coverage","normal_episodes_per_100h","normal_alert_row_fraction",
             "normal_flagged_batch_fraction","fault_coverage","fault_flagged_batch_fraction"]],
        on="candidate",suffixes=("_joint","_own"),validate="one_to_one")
    selected=selected.merge(validation[["candidate","passes_budget"]].rename(columns={"passes_budget":"validation_pass"}),
                            on="candidate",validate="one_to_one")
    selected["benchmark_budget_pass"]=(selected.normal_coverage_own.ge(cfg["min_coverage"]) &
        selected.fault_coverage_own.ge(cfg["min_coverage"]) &
        selected.normal_episodes_per_100h_own.le(cfg["max_episodes_per_100h"]) &
        selected.normal_alert_row_fraction_own.le(cfg["max_alert_row_fraction"]))
    selected["qualifies"]=(selected.validation_pass & selected.benchmark_budget_pass &
                            selected.normal_coverage_joint.ge(cfg["min_coverage"]) &
                            selected.fault_coverage_joint.ge(cfg["min_coverage"]) &
                            selected.scorable_events.gt(0) & selected.new_episode_events.gt(0))
    selected=selected.sort_values(["qualifies","new_episode_events","normal_episodes_per_100h_joint",
                                  "detected_events","median_latency_detected_hr","candidate"],
                                  ascending=[False,False,True,False,True,True],na_position="last").reset_index(drop=True)
    selected["research_rank"]=pd.array([i+1 if ok else pd.NA for i,ok in enumerate(selected.qualifies)],dtype="Int64")
    selected["research_lead"]=selected.research_rank.eq(1).fillna(False)
    # Pairwise complementarity: new onsets on identical, full time-grid support.
    evj=pd.concat(events,ignore_index=True)
    # Event IDs are per-batch, not globally unique.
    pivot=evj.pivot(index=["batch","event_id"],columns="candidate",values="new_episode_within_event").astype(bool)
    pairs=[]
    for a,b in combinations(pivot.columns,2):
        x,y=pivot[a],pivot[b]
        union=int((x|y).sum())
        pairs.append({"candidate_a":a,"candidate_b":b,"total_events":len(pivot),
                      "both_new":int((x&y).sum()),"only_a_new":int((x&~y).sum()),
                      "only_b_new":int((~x&y).sum()),"either_new":union,
                      "new_event_jaccard":float((x&y).sum()/union) if union else np.nan})
    unique=[]
    for name in pivot:
        unique.append({"candidate":name,"new_events":int(pivot[name].sum()),
                       "unique_new_events":int((pivot[name]&pivot.sum(axis=1).eq(1)).sum())})
    return own,joint,pd.DataFrame(group_rows),pd.concat([v.assign(latency_hr=pd.to_numeric(v.latency_hr,errors="coerce")) for v in all_events+events],ignore_index=True),pd.DataFrame(pairs),pd.DataFrame(unique),selected

def alarm_episodes(s,dt):
    """Contiguous managed warning/critical episodes, right-censoring at batch end."""
    rows=[]
    starts=np.flatnonzero(s.episode_start.to_numpy())
    alert=s.alert.to_numpy(); batch=s.batch.to_numpy(); tick=s.tick.to_numpy()
    for lo in starts:
        hi=lo
        while hi+1<len(s) and alert[hi+1] and batch[hi+1]==batch[hi] and tick[hi+1]==tick[hi]+1 and not s.episode_start.iloc[hi+1]:
            hi+=1
        end=hi+1
        if end==len(s) or batch[end]!=batch[hi]: reason="batch_end"
        elif tick[end]!=tick[hi]+1: reason="gap"
        elif not s.eligible.iloc[end]: reason="unsupported"
        elif s.clear.iloc[end]: reason="cleared"
        else: reason="reset"
        g=s.iloc[lo:hi+1]; crit=g.loc[g.critical]
        rows.append({"batch":int(batch[lo]),"split":g.split.iloc[0],"group":g.group.iloc[0],
            "start_tick":int(tick[lo]),"end_tick":int(tick[hi]),"start_hr":float(g.time_hr.iloc[0]),
            "last_alert_hr":float(g.time_hr.iloc[-1]),"alert_samples":len(g),"alert_exposure_hr":len(g)*dt,
            "critical_start_hr":float(crit.time_hr.iloc[0]) if len(crit) else np.nan,
            "max_severity":"critical" if len(crit) else "warning","end_reason":reason,
            "right_censored":reason!="cleared"})
    return pd.DataFrame(rows,columns=["batch","split","group","start_tick","end_tick","start_hr","last_alert_hr",
                  "alert_samples","alert_exposure_hr","critical_start_hr","max_severity","end_reason","right_censored"])
