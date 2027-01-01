"""Phase 2 schema validation and train-only standardization."""
from pathlib import Path
import numpy as np
import pandas as pd
import yaml

KEYS = ["batch", "time_hr", "tick"]
META = KEYS + ["fault_active", "fault_batch", "control", "pat", "batch_reference"]

def load_yaml(path):
    with Path(path).open(encoding="utf-8") as f:
        return yaml.safe_load(f)

def read_phase1(project, feature, root=Path(".")):
    """Read the existing Parquet parts, never touch the original CSV."""
    data = project["data"]
    folder = root / data["processed_dir"]
    parts = sorted(folder.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No Phase 1 Parquet parts at {folder}")
    mapping = {v["source"]: k for k,v in feature["variables"].items()}
    mapping.update({v: ("time_hr" if k == "time" else k)
                    for k,v in feature["metadata"].items()})
    if len(mapping) != len(feature["variables"]) + len(feature["metadata"]):
        raise ValueError("Duplicate source mappings")
    frames = [pd.read_parquet(p, columns=list(mapping)) for p in parts]
    df = pd.concat(frames, ignore_index=True).rename(columns=mapping)
    return validate_frame(df, feature)

def validate_frame(df, cfg):
    df = df.copy()
    for c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="raise")
    if len(df) != cfg["expected_rows"] or df["batch"].nunique() != cfg["expected_batches"]:
        raise ValueError("Unexpected Phase 1 row/batch count; check source and configuration")
    required = ["batch","time_hr","fault_active","fault_batch","control","pat","batch_reference"]
    if not np.isfinite(df[required].to_numpy(dtype=float)).all():
        raise ValueError("Missing or nonfinite metadata")
    for c in ["batch","fault_active","fault_batch","control","pat","batch_reference"]:
        if not np.equal(df[c], np.floor(df[c])).all():
            raise ValueError(f"Noninteger metadata: {c}")
        df[c] = df[c].astype("int64")
    if not (df.batch == df.batch_reference).all():
        raise ValueError("Batch reference mismatch")
    for c in ["fault_active","fault_batch","control"]:
        if not set(df[c]).issubset({0,1}):
            raise ValueError(f"Invalid binary metadata: {c}")
    if (df.fault_active > df.fault_batch).any():
        raise ValueError("Active fault outside fault-designated batch")
    dt = float(cfg["sampling_interval_hr"])
    ticks = np.rint(df["time_hr"] / dt).astype("int64")
    if not np.allclose(df.time_hr, ticks * dt, rtol=0, atol=1e-7):
        raise ValueError("Off-grid sampling time")
    df["tick"] = ticks
    df = df.sort_values(["batch","tick"]).reset_index(drop=True)
    if df.duplicated(["batch","tick"]).any():
        raise ValueError("Duplicate batch/tick")
    if not df.groupby("batch").tick.first().eq(1).all() or not df.groupby("batch").tick.diff().dropna().eq(1).all():
        raise ValueError("Missing or unexpected sampling intervals")
    for c in ["fault_batch","control","pat","batch_reference"]:
        if not df.groupby("batch")[c].nunique().eq(1).all():
            raise ValueError(f"Metadata varies within batch: {c}")
    if not df.groupby("batch").fault_active.max().equals(df.groupby("batch").fault_batch.first()):
        raise ValueError("Fault-active and batch designation disagree")
    online = candidate_columns(cfg)
    if not np.isfinite(df[online].to_numpy(dtype=float)).all():
        raise ValueError("Unexpected missing/nonfinite online values; investigate before fitting")
    return df

def candidate_columns(cfg):
    return [a for a,v in cfg["variables"].items() if v["initial_online"]]

def fit_scaler(frame, training_ids, features, epsilon=1e-12):
    """Return a JSON-serializable train-only scaler and exclusion audit.
    
    NaNs (e.g. warmup/unsupported reference) remain missing. Phase 3 must
    use an explicit complete-case or causal missing-value policy.
    """
    train = frame.loc[frame.batch.isin(training_ids), features]
    if train.empty:
        raise ValueError("No training observations")
    if np.isinf(train.to_numpy(dtype=float)).any():
        raise ValueError("Infinite values in training features")
    params, dropped = {}, {}
    for col in features:
        x = train[col].dropna()
        if len(x) < 2:
            dropped[col] = "insufficient training observations"
            continue
        mean, std = float(x.mean()), float(x.std(ddof=0))
        if not np.isfinite(mean) or not np.isfinite(std) or std <= epsilon:
            dropped[col] = "constant or near-constant in training"
        else:
            params[col] = {"mean":mean,"std":std,"n":int(len(x))}
    return {"fit_batches":sorted(map(int, training_ids)), "parameters":params, "dropped":dropped}

def transform_scaler(frame, scaler):
    """Return model inputs only; no identifiers, metadata or labels."""
    cols = scaler["parameters"]
    return pd.DataFrame({c:(frame[c]-p["mean"])/p["std"] for c,p in cols.items()}, index=frame.index)
