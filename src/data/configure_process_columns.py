
from pathlib import Path

import yaml

from src.data.csv_reader import get_corrected_headers


config_path = Path("config/project_config.yaml")

# Load existing configuration
with open(config_path, "r", encoding="utf-8") as f:
    config = yaml.safe_load(f)

data_config = config["data"]

file_path = (
    Path(data_config["raw_dir"])
    / data_config["process_file"]
)

# Retrieve corrected column names
headers = get_corrected_headers(
    file_path,
    encoding=data_config.get("encoding", "utf-8"),
    delimiter=data_config.get("delimiter", ",")
)

# Select process measurements and metadata,
# excluding Raman spectroscopy columns
selected_columns = headers[:37]

# Define identifier columns
data_config["batch_column"] = "Batch ID"
data_config["time_column"] = "Time (h)"

# Validate identifiers
for col in [
    data_config["batch_column"],
    data_config["time_column"]
]:
    if col not in selected_columns:
        raise ValueError(f"Missing expected column: {col}")

# Populate process columns
data_config["process_columns"] = [
    col for col in selected_columns
    if col not in [
        data_config["batch_column"],
        data_config["time_column"]
    ]
]

data_config["exclude_columns"] = []

# Back up existing configuration
backup_path = config_path.with_suffix(".yaml.bak")

backup_path.write_bytes(config_path.read_bytes())

# Save updated configuration
with open(config_path, "w", encoding="utf-8") as f:
    yaml.safe_dump(
        config,
        f,
        sort_keys=False,
        allow_unicode=True
    )

print("\nSELECTED COLUMNS")
for i, col in enumerate(selected_columns):
    print(f"{i:3d}: {col}")

print("\nCONFIGURATION UPDATED")
print("Batch column:", data_config["batch_column"])
print("Time column:", data_config["time_column"])
print("Process columns:", len(data_config["process_columns"]))
print("Total selected columns:", len(selected_columns))
print("Backup saved to:", backup_path)
