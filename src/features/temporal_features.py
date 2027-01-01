"""Only current and past samples from the same batch are used."""
import numpy as np
import pandas as pd
from .preprocessing import KEYS

def build_temporal(df, columns, config, dt):
    df = df.sort_values(["batch","tick"]).reset_index(drop=True)
    g = df.groupby("batch",sort=False)
    features = {}
    for c in columns:
        for lag in config["lag_samples"]:
            if int(lag)!=lag or lag<1:
                raise ValueError("Lag must be a positive integer")
            features[f"{c}__lag_{lag}"] = g[c].shift(int(lag))
        features[f"{c}__rate_per_hr"] = g[c].diff()/dt
        for hours in config["rolling_hours"]:
            n = round(hours/dt)
            if n < 2 or not np.isclose(n*dt,hours):
                raise ValueError("Rolling window must be >=2 grid samples")
            roll = g[c].rolling(n,min_periods=n)
            features[f"{c}__mean_{n}"] = roll.mean().reset_index(level=0,drop=True)
            features[f"{c}__std_{n}"] = roll.std(ddof=0).reset_index(level=0,drop=True)
    return pd.concat([df[KEYS],pd.DataFrame(features)],axis=1)
