"""Comparable Phase 3/4 metrics; never recalibrates or restarts persistence."""
import numpy as np
import pandas as pd
from src.monitoring.alerts import metrics
from src.monitoring.evaluation import event_summary


def summarize_events(scored, dt):
    ev = event_summary(scored, dt)
    if ev.empty:
        return {"total_events": 0, "scorable_events": 0, "detected_events": 0,
                "new_episode_events": 0, "already_active_events": 0,
                "detection_rate_all_events": None, "median_latency_detected_hr": None}
    hit = ev.loc[ev.detected]
    return {"total_events": len(ev), "scorable_events": int(ev.scorable.sum()),
            "detected_events": int(ev.detected.sum()),
            "new_episode_events": int(ev.new_episode_within_event.sum()),
            "already_active_events": int(ev.already_active_at_start.sum()),
            "detection_rate_all_events": float(ev.detected.mean()),
            "median_latency_detected_hr": float(hit.latency_hr.median()) if len(hit) else None}


def aggregate_model(scored, dt, batch_model, provisional):
    normal = scored.loc[scored.split.ne("fault_test")]
    fault = scored.loc[scored.split.eq("fault_test")]
    result = {}
    for label, frame in [("normal", normal), ("fault", fault)]:
        result.update({f"{label}_{k}": v for k, v in metrics(frame, frame, dt, batch_model).items()})
    if provisional and not batch_model:
        result.update(summarize_events(scored, dt))
    return result


def paired_reports(ml, baseline, dt, batch_model, provisional):
    """Same rows/batches and same joint eligibility, original frozen alert states.

    For event metrics preserve the complete time grid including unsupported
    rows; do not treat them as normal or restart persistence after masking.
    """
    keys = ["batch"] if batch_model else ["batch", "tick", "time_hr"]
    meta = ["split", "group", "fault_batch"]+([] if batch_model else ["fault_active"])
    flags = ["eligible", "alert", "episode_start"]
    cols = keys+meta+flags
    joined = ml[cols].merge(baseline[cols], on=keys, validate="one_to_one",
                            suffixes=("_ml", "_pca"), how="outer", indicator=True)
    if not joined._merge.eq("both").all():
        raise ValueError("Phase 3/4 held-out key mismatch")
    for c in meta:
        if not joined[c+"_ml"].equals(joined[c+"_pca"]):
            raise ValueError(f"Phase 3/4 metadata mismatch: {c}")
    common = joined.eligible_ml & joined.eligible_pca
    group_rows, event_rows = [], []
    for tag in ["ml", "pca"]:
        frame = joined[keys].copy()
        for c in meta:
            frame[c] = joined[c+"_"+tag]
        frame["eligible"] = common
        frame["alert"] = joined["alert_"+tag] & common
        frame["episode_start"] = joined["episode_start_"+tag] & common
        frame = frame.sort_values(keys).reset_index(drop=True)
        for (split, group), g in frame.groupby(["split", "group"], sort=True):
            group_rows.append({"detector": tag, "split": split, "group": group,
                               **metrics(g, g, dt, batch_model)})
        if provisional and not batch_model:
            event_rows.append({"detector": tag, **summarize_events(frame, dt)})
    return group_rows, event_rows
