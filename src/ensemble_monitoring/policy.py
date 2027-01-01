"""Causal alarms and train-only rank fusion, independent of fault labels."""
import numpy as np
import pandas as pd
from src.monitoring.alerts import metrics

def positive_int(n):
    return isinstance(n, int) and not isinstance(n, bool) and n > 0

def rank_reference(values, minimum):
    a = np.asarray(values, dtype=float)
    a = np.sort(a[np.isfinite(a)])
    if len(a) < minimum or a[0] == a[-1]:
        raise ValueError("Insufficient varying normal training scores for rank fusion")
    return a

def percentile(values, ref):
    a = np.asarray(values, dtype=float)
    out = np.full(a.shape, np.nan)
    valid = np.isfinite(a)
    # Right-continuous empirical CDF, not a calibrated fault probability.
    out[valid] = np.searchsorted(ref, a[valid], side="right") / len(ref)
    return out

def evidence(frame, core, refs):
    eligible = frame[
        [f"{m}__eligible" for m in core]
    ].all(axis=1).to_numpy(dtype=bool, copy=True)
    votes = frame[
        [f"{m}__alert" for m in core]
    ].sum(axis=1).to_numpy(dtype=int)
    ranks = np.column_stack([
        percentile(frame[f"{m}__ratio"], refs[m])
        for m in core
    ])
    eligible = eligible & np.isfinite(ranks).all(axis=1)
    fusion = np.where(
        eligible,
        ranks.mean(axis=1),
        np.nan
    )

    return eligible, votes, fusion

def managed_flags(keys, eligible, candidate, votes, persistence, alarm):
    """Warning after consecutive candidate rows; critical latches; clear after N false rows.

    Any unsupported observation, gap or batch boundary resets state. The row
    completing a clear run is no longer alerted. No labels or future samples used.
    """
    if not positive_int(persistence):
        raise ValueError("Invalid persistence")
    eligible = np.asarray(eligible, bool)
    candidate = np.asarray(candidate, bool) & eligible
    votes = np.asarray(votes, int)
    if not (len(keys) == len(eligible) == len(candidate) == len(votes)):
        raise ValueError("Evidence length mismatch")
    n = len(keys)
    active = np.zeros(n, bool); start = active.copy(); critical = active.copy()
    escalate = active.copy(); cleared = active.copy(); reset = active.copy()
    b, t = keys.batch.to_numpy(), keys.tick.to_numpy()
    severity = np.full(n, "normal", dtype=object)
    run = quiet = agree = 0
    armed = latched = False
    for i in range(n):
        boundary = i == 0 or b[i] != b[i-1] or t[i] != t[i-1]+1
        if boundary or not eligible[i]:
            reset[i] = armed
            armed = latched = False
            run = quiet = agree = 0
        if not eligible[i]:
            severity[i] = "unavailable"
            continue
        run = run+1 if candidate[i] else 0
        if not armed and run >= persistence:
            armed = True; start[i] = True; quiet = 0
        if armed:
            quiet = 0 if candidate[i] else quiet+1
            if quiet >= alarm["clear_samples"]:
                armed = latched = False
                quiet = agree = 0
                cleared[i] = True
        if armed:
            agree = agree+1 if votes[i] >= alarm["critical_votes"] else 0
            if not latched and agree >= alarm["critical_samples"]:
                latched = True; escalate[i] = True
            active[i] = True; critical[i] = latched
            severity[i] = "critical" if latched else "warning"
        elif candidate[i] or votes[i] > 0:
            severity[i] = "advisory"
    return pd.DataFrame({"eligible":eligible, "exceedance":candidate, "alert":active,
                         "episode_start":start, "critical":critical, "critical_start":escalate,
                         "clear":cleared, "reset":reset, "severity":severity}, index=keys.index)

def apply_policy(frame, core, refs, spec, alarm):
    eligible, votes, fusion = evidence(frame, core, refs)
    if spec["kind"] == "vote":
        signal = votes.astype(float)
        candidate = signal >= spec["votes"]
    elif spec["kind"] == "fusion":
        signal = fusion
        candidate = signal > spec["limit"]
    else:
        raise ValueError("Unknown policy kind")
    result = managed_flags(frame, eligible, candidate, votes, spec["persistence"], alarm)
    result["vote_count"] = np.where(eligible, votes, np.nan)
    result["fusion_score"] = fusion
    result["policy_score"] = np.where(eligible, signal, np.nan)
    return result

def passes(m, cfg):
    return (m["eligible_rows"] > 0 and m["coverage"] >= cfg["min_coverage"]
            and m["episodes_per_100h"] <= cfg["max_episodes_per_100h"]
            and m["alert_row_fraction"] <= cfg["max_alert_row_fraction"])

def calibrate(frame, core, refs, cfg, alarm, dt):
    """Return only feasible policies, with complete validation grid including failures."""
    if frame.empty or not frame.split.eq("validation").all() or frame.fault_batch.ne(0).any() or frame.fault_active.ne(0).any():
        raise ValueError("Ensemble calibration requires exclusively normal validation rows")
    eligible, votes, fusion = evidence(frame, core, refs)
    if not eligible.any():
        raise ValueError("No jointly eligible validation rows")
    n = len(core)
    groups = {}
    for name, count in (("vote_or", 1), ("vote_majority", n//2+1), ("vote_and", n)):
        groups[name] = [{"kind":"vote", "votes":count, "persistence":p}
                        for p in cfg["vote_persistence_samples"]]
    groups["rank_fusion"] = [
        {"kind":"fusion","quantile":q,"limit":float(np.quantile(fusion[eligible],q,method="higher")),
         "persistence":p}
        for q in cfg["fusion_quantiles"] for p in cfg["fusion_persistence_samples"]]
    selected, rows = {}, []
    for name, specs in groups.items():
        for spec in specs:
            f = apply_policy(frame, core, refs, spec, alarm)
            m = metrics(frame, f, dt)
            usable = spec["kind"] != "fusion" or spec["limit"] < 1
            ok = usable and passes(m, cfg)
            chosen = ok and name not in selected
            if chosen:
                selected[name] = spec
            rows.append({"policy":name, **spec, **m, "critical_rows":int(f.critical.sum()),
                         "usable_threshold":usable, "passes_budget":ok, "selected":chosen})
    return selected, pd.DataFrame(rows)
