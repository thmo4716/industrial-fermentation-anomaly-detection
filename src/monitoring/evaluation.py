"""Held-out batch and provisional event summaries; never tunes a model."""
import numpy as np
import pandas as pd
from .alerts import metrics

def groups_summary(scored, dt, batch_model=False):
    result=[]
    for (split,group),g in scored.groupby(["split","group"],sort=True):
        result.append({"split":split,"group":group,**metrics(g,g,dt,batch_model)})
    return pd.DataFrame(result)

def batch_summary(scored, dt, batch_model=False):
    r=[]
    for b,g in scored.groupby("batch",sort=True):
        item={"batch":int(b),"split":g.split.iloc[0],"group":g.group.iloc[0],**metrics(g,g,dt,batch_model)}
        item["first_alert_hr"]=float(g.loc[g.alert,"time_hr"].min()) if not batch_model and g.alert.any() else None
        r.append(item)
    return pd.DataFrame(r)

def event_summary(scored, dt):
    """Provisional contiguous positive fault-reference intervals on full batch grid.
    
    'Detected' means an active alert at any eligible point within the positive
    interval; distinguish pre-existing alarms and newly started alarms.
    """
    rows=[]
    for b,g in scored.loc[scored.split.eq("fault_test")].groupby("batch"):
        g=g.sort_values("tick").reset_index(drop=True)
        active=g.fault_active.eq(1).to_numpy()
        ticks=g.tick.to_numpy()
        prev=np.r_[False,active[:-1] & (np.diff(ticks)==1)]
        begin=active & ~prev
        event=np.cumsum(begin)
        for eid,eg in g.loc[active].groupby(event[active]):
            first=eg.iloc[0]; hit=eg.loc[eg.alert.eq(True)]
            detectable=bool(eg.eligible.any())
            prior=g.loc[g.tick.eq(first.tick-1),"alert"]
            already=bool(first.alert and len(prior) and prior.iloc[0])
            rows.append({"batch":int(b),"event_id":int(eid),"start_hr":float(first.time_hr),
                "end_hr":float(eg.time_hr.iloc[-1]),"positive_samples":len(eg),
                "eligible_samples":int(eg.eligible.sum()),"coverage":float(eg.eligible.mean()),
                "scorable":detectable,"detected":bool(len(hit)),
                "already_active_at_start":already,"new_episode_within_event":bool(eg.episode_start.any()),
                "first_alert_hr":float(hit.time_hr.iloc[0]) if len(hit) else None,
                "latency_hr":float((hit.tick.iloc[0]-first.tick)*dt) if len(hit) else None})
    return pd.DataFrame(rows)

def point_metrics(scored,dt):
    """Evaluate provisional point labels only on eligible samples.
    Normal-batch false alarms are distinguished from non-active fault-batch samples.
    """
    rows=[]
    for (split,group),g in scored.groupby(["split","group"]):
        ok=g[g.eligible]
        a=ok.alert.to_numpy(); y=ok.fault_active.eq(1).to_numpy()
        tp=int((a&y).sum());fp=int((a&~y).sum());fn=int((~a&y).sum());tn=int((~a&~y).sum())
        rows.append({"split":split,"group":group,"eligible":len(ok),"tp":tp,"fp":fp,"fn":fn,"tn":tn,
                     "precision":tp/(tp+fp) if tp+fp else None,
                     "recall":tp/(tp+fn) if tp+fn else None,
                     "f1":2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None,
                     "nonactive_alert_fraction":fp/(fp+tn) if fp+tn else None})
    return pd.DataFrame(rows)


def matched_common_summary(a, b, dt):
    """Compare frozen common-variable PCA on mutually held-out, jointly scorable rows.

    Keep original causal alarm states and episode starts; do not restart
    persistence on a restricted grid. Group-level coverage uses all mutually
    held-out rows, not just rows supported by both reference profiles.
    """
    keys=["batch","tick","time_hr","group"]
    cols=keys+["eligible","alert","episode_start"]
    joined=a[cols].merge(b[cols],on=keys,validate="one_to_one",suffixes=("_A","_B"))
    results=[]
    for group,g in joined.groupby("group",sort=True):
        shared=g.loc[g.eligible_A & g.eligible_B]
        for e in ("A","B"):
            flags=shared[[f"{name}_{e}" for name in ("eligible","alert","episode_start")]].copy()
            flags.columns=["eligible","alert","episode_start"]
            m=metrics(shared,flags,dt)
            results.append({"experiment":e,"group":group,"mutually_heldout_rows":len(g),
                            "mutually_heldout_batches":g.batch.nunique(),
                            "joint_coverage":len(shared)/len(g),
                            **{k:v for k,v in m.items() if k not in {"total_rows","total_batches","coverage"}}})
    return pd.DataFrame(results)
