
import csv
from collections import Counter
from pathlib import Path

import pandas as pd
import yaml


# Load project configuration
with open("config/project_config.yaml", "r") as f:
    config = yaml.safe_load(f)

data_config = config["data"]

file_path = (
    Path(data_config["raw_dir"])
    / data_config["process_file"]
)

# Inspect raw CSV structure
with open(
    file_path,
    "r",
    encoding=data_config.get("encoding", "utf-8"),
    newline=""
) as f:

    reader = csv.reader(
        f,
        delimiter=data_config.get("delimiter", ",")
    )

    header = next(reader)

    print("\nHEADER COLUMN COUNT")
    print(len(header))

    print("\nFIRST 50 COLUMN NAMES")

    for i, name in enumerate(header[:50]):
        print(f"{i:4d}: {name!r}")

    row_lengths = Counter()
    sample_rows = []

    for i, row in enumerate(reader):

        row_lengths[len(row)] += 1

        if i < 5:
            sample_rows.append(row)

        if i >= 4999:
            break

    print("\nDATA ROW COLUMN COUNTS")
    print(row_lengths)

    print("\nHEADER AND RAW DATA COMPARISON")

    for i in range(min(50, len(header))):

        values = [
            row[i] if i < len(row) else None
            for row in sample_rows
        ]

        print(f"{i:4d} | {header[i]} | {values}")


# Inspect pandas interpretation
df = pd.read_csv(
    file_path,
    nrows=5000,
    encoding=data_config.get("encoding", "utf-8"),
    sep=data_config.get("delimiter", ",")
)

print("\nPANDAS DATAFRAME SHAPE")
print(df.shape)

print("\nDATAFRAME INDEX")
print(df.index[:10])

print("\nFIRST 45 COLUMNS")
print(df.iloc[:5, :45].T.to_string())


# Export validation results
output_dir = Path(data_config["inspection_dir"])
output_dir.mkdir(parents=True, exist_ok=True)

comparison = pd.DataFrame({
    "column_position": range(len(header)),
    "header": header
})

for i, row in enumerate(sample_rows):

    comparison[f"raw_row_{i}"] = [
        row[j] if j < len(row) else None
        for j in range(len(header))
    ]

comparison.to_csv(
    output_dir / "raw_structure_validation.csv",
    index=False
)

df.iloc[:, :50].to_csv(
    output_dir / "parsed_data_sample.csv",
    index=True
)

print("\nValidation reports saved successfully.")
