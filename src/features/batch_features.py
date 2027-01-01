"""Completed-batch summaries only, never join back into online features."""
import pandas as pd

def build_batch(df, raw_columns, residual, dt):
    g = df.groupby("batch",sort=True)
    out = g[raw_columns].agg(["mean","std","min","max","last"])
    out.columns = [f"{c}__batch_{stat}" for c,stat in out.columns]
    out["duration_hr"] = g.tick.max()*dt
    r = residual.set_index("batch")
    z = r.filter(regex="__z$")
    abs_z = z.abs().groupby(level=0)
    for col in z:
        out[col+"__batch_mean_abs"] = abs_z[col].mean()
        out[col+"__batch_max_abs"] = abs_z[col].max()
    coverage = z.notna().groupby(level=0).mean()
    coverage.columns = [c+"__coverage" for c in coverage]
    context = pd.DataFrame(index=out.index)
    for c in ["penicillin","substrate","generated_heat","penicillin_offline","biomass_offline","paa_offline","ammonia_offline","viscosity_offline"]:
        if c in df:
            context[c+"__last_observed"] = g[c].last()
            context[c+"__last_observed_hr"] = df.loc[df[c].notna()].groupby("batch").time_hr.max()
    return out.reset_index(), coverage.reset_index(), context.reset_index()
