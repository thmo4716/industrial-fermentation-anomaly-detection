
from pathlib import Path

import pandas as pd

inspection_dir = Path("reports/inspection")

df = pd.read_csv(
    inspection_dir / "validated_batch_metadata.csv"
)

batch_col = "Batch ID"
time_col = "Time (h)"
fault_col = "Fault reference(Fault_ref:Fault ref)"

df = df.sort_values(
    [batch_col, time_col]
).reset_index(drop=True)

# Identify changes in fault status within each batch
df["previous_fault_status"] = (
    df.groupby(batch_col)[fault_col]
    .shift()
    .fillna(0)
)

df["fault_start"] = (
    (df[fault_col] == 1)
    & (df["previous_fault_status"] == 0)
)

df["fault_event_id"] = (
    df.groupby(batch_col)["fault_start"]
    .cumsum()
)

# Summarize contiguous fault events
events = (
    df.loc[df[fault_col] == 1]
    .groupby([batch_col, "fault_event_id"])
    .agg(
        fault_start_hr=(time_col, "min"),
        fault_end_hr=(time_col, "max"),
        fault_observations=(time_col, "size")
    )
    .reset_index()
)

events["fault_duration_hr"] = (
    events["fault_observations"] * 0.2
)

# Summarize fault activity by batch
batch_summary = df.groupby(batch_col).agg(
    batch_duration_hr=(time_col, "max"),
    observations=(time_col, "size"),
    batch_fault_flag=("Fault flag", "max"),
    active_fault_observations=(fault_col, "sum"),
    fault_event_count=("fault_start", "sum")
)

batch_summary["active_fault_duration_hr"] = (
    batch_summary["active_fault_observations"] * 0.2
)

batch_summary["active_fault_percentage"] = (
    100
    * batch_summary["active_fault_observations"]
    / batch_summary["observations"]
)

first_fault = (
    df.loc[df[fault_col] == 1]
    .groupby(batch_col)[time_col]
    .min()
)

batch_summary["first_fault_time_hr"] = first_fault

# Export reports
events.to_csv(
    inspection_dir / "fault_event_summary.csv",
    index=False
)

batch_summary.to_csv(
    inspection_dir / "fault_batch_summary.csv"
)

print("\nFAULT EVENTS")
print(events.to_string(index=False))

print("\nFAULT-DESIGNATED BATCHES")
print(
    batch_summary.loc[
        batch_summary["batch_fault_flag"] == 1
    ].to_string()
)

print("\nTotal candidate fault events:", len(events))

print("\nFault event inspection complete.")
