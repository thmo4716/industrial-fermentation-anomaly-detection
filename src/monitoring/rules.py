"""Reference-envelope and recipe conformance scores from frozen Phase 2 profiles."""
import numpy as np
import pandas as pd

def fit_rule(raw_training, ref, variables, kind, absolute_tolerances=None):
    """Fit recipe denominators from training rows only; reference is already frozen."""
    if not variables:
        raise ValueError(f"No variables for {kind}")
    if kind not in {"univariate","recipe"}:
        raise ValueError(kind)
    tol=absolute_tolerances or {}
    if any(not np.isfinite(v) or v<0 for v in tol.values()):
        raise ValueError("Absolute tolerances must be finite and nonnegative")
    model={"kind":kind,"features":list(variables)}
    if kind=="recipe":
        j=raw_training.merge(ref,on="tick",how="left",validate="many_to_one",suffixes=("","_ref"),sort=False)
        supported=j.supported.eq(True)
        den={}
        for c in variables:
            d=(j[c]-j[c+"__median"]).abs().where(supported)
            if not d.notna().any():
                raise ValueError(f"No reference support for {c}")
            den[c]=max(float(d.max()),float(tol.get(c,0.0)),1e-12)
        model["training_max_or_tolerance"]=den
        model["absolute_tolerances"]={c:float(tol.get(c,0)) for c in variables}
    return model

def score_rule(raw, ref, model):
    j=raw.merge(ref,on="tick",how="left",validate="many_to_one",suffixes=("","_ref"),sort=False)
    if not j[["batch","tick"]].equals(raw[["batch","tick"]].reset_index(drop=True)):
        raise ValueError("Reference join changed row keys")
    valid=j.supported.eq(True).to_numpy()
    scores={}
    for c in model["features"]:
        scale=j[c+"__scale"].to_numpy(dtype=float)
        if model["kind"]=="univariate":
            # Distance beyond observed 5–95% envelope, normalized by frozen scale.
            d=np.maximum(np.maximum(j[c+"__q_low"]-j[c],j[c]-j[c+"__q_high"]),0).to_numpy(dtype=float)
        else:
            d=(j[c]-j[c+"__median"]).abs().to_numpy(dtype=float)
            scale=np.maximum(scale,model["training_max_or_tolerance"][c])
        usable=valid & np.isfinite(d) & np.isfinite(scale) & (scale>0)
        scores[c]=np.divide(d,scale,out=np.full(len(j),np.nan),where=usable)
    components=pd.DataFrame(scores,index=raw.index)
    # Complete case: a missing required channel is not evidence of normality.
    score=components.max(axis=1,skipna=False).rename("rule_score").to_frame()
    return score,{"rule_score":components}
