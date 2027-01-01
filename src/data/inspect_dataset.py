import argparse
import csv
import pandas as pd
from .common import load_config, resolve_path

def read_header(path, encoding="utf-8", delimiter=","):
    with open(path, "r", newline="", encoding=encoding, errors="replace") as f:
        return next(csv.reader(f, delimiter=delimiter))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/project_config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    d = cfg["data"]
    raw_dir = resolve_path(d["raw_dir"])
    report_dir = resolve_path(d["inspection_dir"])
    report_dir.mkdir(parents=True, exist_ok=True)
    process_path = raw_dir / d["process_file"]
    stats_path = raw_dir / d["statistics_file"]

    if not process_path.exists():
        raise FileNotFoundError(f"Missing time-series file: {process_path}")
    if not stats_path.exists():
        raise FileNotFoundError(f"Missing statistics file: {stats_path}")

    header = read_header(process_path, d.get("encoding", "utf-8"), d.get("delimiter", ","))
    sample = pd.read_csv(process_path, nrows=5000, encoding=d.get("encoding", "utf-8"),
                         sep=d.get("delimiter", ","), low_memory=False)
    pattern = d.get("spectral_name_regex", "(?i)(raman|spectr)")
    inventory = pd.DataFrame({
        "column": sample.columns,
        "sample_dtype": [str(sample[c].dtype) for c in sample.columns],
        "sample_non_null": [int(sample[c].notna().sum()) for c in sample.columns],
        "sample_missing_pct": [float(sample[c].isna().mean() * 100) for c in sample.columns],
        "sample_nunique": [int(sample[c].nunique(dropna=True)) for c in sample.columns],
        "sample_example": [str(sample[c].dropna().iloc[0])[:100] if sample[c].notna().any() else "" for c in sample.columns],
    })
    inventory["likely_spectral_by_name"] = inventory["column"].str.contains(pattern, regex=True, na=False)
    inventory.to_csv(report_dir / "column_inventory.csv", index=False)
    sample.describe(include="all").transpose().to_csv(report_dir / "sample_profile.csv")

    stats = pd.read_csv(stats_path, encoding=d.get("encoding", "utf-8"), sep=d.get("delimiter", ","))
    stats.to_csv(report_dir / "statistics_file_copy.csv", index=False)

    print(f"Header columns: {len(header):,}")
    print(f"Sample shape: {sample.shape}")
    print(f"Statistics shape: {stats.shape}")
    print(inventory[["column", "sample_dtype", "sample_missing_pct", "likely_spectral_by_name"]].head(40).to_string(index=False))
    print(f"Reports saved to {report_dir.resolve()}")
    print("Review column_inventory.csv before configuring process_columns.")

if __name__ == "__main__":
    main()
