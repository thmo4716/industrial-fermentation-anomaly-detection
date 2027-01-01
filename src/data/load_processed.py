from pathlib import Path
import pandas as pd

def load_parquet_sample(path="data/processed/process_parquet", nrows=100_000):
    folder = Path(path)
    parts = sorted(folder.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No Parquet parts found in {folder}")
    frames, remaining = [], nrows
    for part in parts:
        frame = pd.read_parquet(part)
        frames.append(frame.iloc[:remaining])
        remaining -= min(len(frame), remaining)
        if remaining <= 0:
            break
    return pd.concat(frames, ignore_index=True)

def load_parquet_all(path="data/processed/process_parquet"):
    folder = Path(path)
    parts = sorted(folder.glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError(f"No Parquet parts found in {folder}")
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
