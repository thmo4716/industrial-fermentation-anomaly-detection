"""Historical elapsed-time reference profiles, fitted only on training batches."""
import numpy as np
import pandas as pd

def fit_reference(df, columns, training_ids, cfg):
    train = df.loc[df.batch.isin(training_ids), ["batch","tick","time_hr"]+columns]
    if train.empty:
        raise ValueError("No reference training rows")
    # One row per batch at a tick; no interpolation or future batch-length normalization.
    grouped = train.groupby("tick")
    n_batches = grouped.batch.nunique()
    supported = n_batches.ge(cfg["min_batches"])
    values = {"time_hr":grouped.time_hr.first(),"n_batches":n_batches,"supported":supported}
    for c in columns:
        stats = grouped[c]
        fraction = cfg.get("scale_floor_fraction_by_variable", {}).get(c, cfg["scale_floor_fraction"])

        floor = max(float(train[c].std(ddof=0)) * fraction,cfg["absolute_scale_floor"])
        std = stats.std(ddof=0)
        for suffix, series in {"median":stats.median(),
            "q_low":stats.quantile(cfg["lower_quantile"]),
            "q_high":stats.quantile(cfg["upper_quantile"]),
            "std":std,"scale":std.clip(lower=floor)}.items():
            values[c+"__"+suffix] = series.where(supported,np.nan)
    return pd.DataFrame(values).reset_index()
