"""Causal process-control features; physical ratios opt in after unit verification."""
import numpy as np
import pandas as pd
from .preprocessing import KEYS

def build_domain(df, dt, config):
    df = df.sort_values(["batch","tick"]).reset_index(drop=True)
    out = df[KEYS].copy()
    # Rectangular, end-of-interval convention: each 0.2 h sample represents
    # the preceding interval; these are nominal estimates, not measured totals.
    for c in ["sugar_feed","paa_feed","oil_feed","acid_flow","base_flow","heating_flow","cooling_flow"]:
        out[c+"__cumulative_nominal_l"] = df[c].groupby(df.batch).cumsum()*dt
    out["acid_base_combined_rate"] = df.acid_flow+df.base_flow
    out["thermal_combined_rate"] = df.heating_flow+df.cooling_flow
    if config.get("enable_provisional_unit_features",False):
        volume = df.vessel_volume.where(df.vessel_volume>0)
        our = df.our.where(df.our>0)
        # Source-labeled g/min and g/h; use only if documentation confirms units.
        out["our_g_per_min_per_l"] = df.our/volume
        out["cer_g_per_hr_per_l"] = df.cer/volume
        out["rq_provisional"] = (df.cer/44.01)/(our*60/32.00)
        # Weight may include vessel tare: do not call this broth density.
        out["weight_volume_ratio_kg_l"] = df.vessel_weight/volume
    return out.replace([np.inf,-np.inf],np.nan)
