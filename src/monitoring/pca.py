"""Centered standardized PCA, JSON-serializable fit and additive contributions."""
import numpy as np
import pandas as pd

def fit_pca(training, features, cfg, max_components):
    """Fit only rows explicitly supplied as training. No metadata in features."""
    if len(set(features)) != len(features) or not features:
        raise ValueError("Invalid candidate feature list")
    arr = training[features].to_numpy(dtype=float)
    if np.isinf(arr).any():
        raise ValueError("Infinite training input")
    complete = np.isfinite(arr).all(axis=1)
    x = arr[complete]
    if len(x) < 3:
        raise ValueError("Too few complete training examples")
    means = x.mean(axis=0)
    std = x.std(axis=0, ddof=0)
    keep = std > cfg["constant_sd_tol"]
    if keep.sum() < 2:
        raise ValueError("PCA requires at least two varying features")
    kept = [c for c,k in zip(features,keep) if k]
    x = (x[:,keep] - means[keep])/std[keep]
    # SVD provides stable eigenvalues even with collinear process channels.
    _, singular, vt = np.linalg.svd(x, full_matrices=False)
    eig = singular**2/(len(x)-1)
    rank = int((eig > eig[0]*cfg["relative_rank_tol"]).sum())
    if rank < 1:
        raise ValueError("Zero training rank")
    cumulative = np.cumsum(eig[:rank])/eig.sum()
    requested = int(np.searchsorted(cumulative,cfg["explained_variance_target"])+1)
    # Keep at least one nonzero residual direction if rank permits.
    k = max(1,min(requested, int(max_components), max(1,rank-1),len(x)-2))
    return {"kind":"pca","features":kept,"candidates":list(features),
            "dropped_training_constant":[c for c,kp in zip(features,keep) if not kp],
            "mean":means[keep].tolist(),"std":std[keep].tolist(),
            "loadings":vt[:k].T.tolist(),"eigenvalues":eig[:k].tolist(),
            "explained_variance_fraction":float(eig[:k].sum()/eig.sum()),
            "all_eigenvalues":eig.tolist(),"rank":rank,"n_components":k,
            "training_rows":int(len(x)), "training_rows_excluded":int((~complete).sum())}

def score_pca(frame, model):
    """Return scores and per-variable contributions; unsupported rows stay NaN."""
    cols=model["features"]
    a=frame[cols].to_numpy(dtype=float)
    valid=np.isfinite(a).all(axis=1)
    x=(a[valid]-model["mean"])/model["std"]
    p=np.asarray(model["loadings"]); lam=np.asarray(model["eigenvalues"])
    t=x@p
    resid=x-t@p.T
    # T² contributions are signed; SPE contributions nonnegative.
    tcon=x*((t/lam)@p.T)
    qcon=resid**2
    scores=pd.DataFrame(np.nan,index=frame.index,columns=["t2","spe"])
    scores.loc[valid,"t2"]=np.maximum((t**2/lam).sum(axis=1),0)
    scores.loc[valid,"spe"]=qcon.sum(axis=1)
    contributions={}
    for key,val in [("t2",tcon),("spe",qcon)]:
        a=np.full((len(frame),len(cols)),np.nan)
        a[valid]=val
        contributions[key]=pd.DataFrame(a,index=frame.index,columns=cols)
    return scores, contributions
