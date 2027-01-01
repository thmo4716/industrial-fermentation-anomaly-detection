
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.data.csv_reader import read_indpensim_csv


with open("config/project_config.yaml", "r") as f:
    config = yaml.safe_load(f)["data"]

file_path = (
    Path(config["raw_dir"])
    / config["process_file"]
)

metadata_columns = [
    "Time (h)",
    "Fault reference(Fault_ref:Fault ref)",
    "0 - Recipe driven 1 - Operator controlled(Control_ref:Control ref)",
    "PAT reference",
    "Batch reference(Batch_ref:Batch ref)",
    "Batch ID",
    "Fault flag"
]

# Load only metadata columns
df = read_indpensim_csv(
    file_path,
    encoding=config["encoding"],
    delimiter=config["delimiter"],
    usecols=metadata_columns
)

print("\nDATASET SHAPE")
print(df.shape)

print("\nUNIQUE VALUES")
for col in metadata_columns[1:]:
    print(f"\n{col}")
    print(sorted(df[col].dropna().unique()))

# Validate batch identifiers
batch_ids = sorted(df["Batch ID"].dropna().unique())

assert batch_ids == list(range(1, 101)), (
    "Unexpected batch identifiers"
)

assert df["Batch ID"].notna().all(), (
    "Missing batch identifiers"
)

assert df["Fault flag"].notna().all(), (
    "Missing fault flags"
)

assert set(df["Fault flag"].unique()).issubset({0, 1}), (
    "Unexpected fault flag values"
)

# Validate unique batch-time combinations
assert not df.duplicated(
    subset=["Batch ID", "Time (h)"]
).any(), "Duplicate batch-time observations"

# Validate sampling intervals
time_diff = df.groupby("Batch ID")["Time (h)"].diff()

invalid_intervals = (
    time_diff.notna()
    & ~np.isclose(time_diff, 0.2)
)

print("\nUNEXPECTED SAMPLING INTERVALS")
print(invalid_intervals.sum())

# Summarize each batch
batch_summary = df.groupby("Batch ID").agg(
    observations=("Time (h)", "size"),
    start_time=("Time (h)", "min"),
    end_time=("Time (h)", "max"),
    fault_reference=(
        "Fault reference(Fault_ref:Fault ref)", "max"
    ),
    control_reference=(
        "0 - Recipe driven 1 - Operator controlled(Control_ref:Control ref)",
        "first"
    ),
    pat_reference=("PAT reference", "first"),
    batch_reference=(
        "Batch reference(Batch_ref:Batch ref)", "first"
    ),
    fault_observations=("Fault flag", "sum"),
    fault_flag=("Fault flag", "max")
)

# Determine first flagged observation
fault_onset = (
    df.loc[df["Fault flag"] == 1]
    .groupby("Batch ID")["Time (h)"]
    .min()
)

batch_summary["first_flagged_time"] = fault_onset

batch_summary["fault_percentage"] = (
    100 * batch_summary["fault_observations"]
    / batch_summary["observations"]
)

output_dir = Path(config["inspection_dir"])
output_dir.mkdir(parents=True, exist_ok=True)

batch_summary.to_csv(
    output_dir / "validated_batch_summary.csv"
)

df.to_csv(
    output_dir / "validated_batch_metadata.csv",
    index=False
)

print("\nBATCH SUMMARY")
print(batch_summary.to_string())

print("\nTOTAL BATCHES")
print(len(batch_summary))

print("\nBATCHES WITH FAULT FLAGS")
print(batch_summary["fault_flag"].sum())

print("\nValidation complete.")
