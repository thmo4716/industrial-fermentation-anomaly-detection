import argparse
import pandas as pd
from .common import load_config, resolve_path
from src.data.csv_reader import read_indpensim_csv

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config/project_config.yaml")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    cfg = load_config(args.config)
    d = cfg["data"]
    source = resolve_path(d["raw_dir"]) / d["process_file"]
    output_dir = resolve_path(d["processed_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    batch_col = d.get("batch_column")
    time_col = d.get("time_column")
    process_cols = d.get("process_columns") or []
    if not batch_col or not process_cols:
        raise ValueError("Set batch_column and process_columns in config after inspecting the source schema.")
    selected = list(dict.fromkeys([batch_col] + ([time_col] if time_col else []) + process_cols))
    selected = [c for c in selected if c and c not in set(d.get("exclude_columns") or [])]

    existing = list(output_dir.glob("part-*.parquet"))
    if existing and not args.overwrite:
        raise FileExistsError("Parquet output already exists. Use --overwrite to replace it.")
    if args.overwrite:
        for p in existing:
            p.unlink()

    reader = read_indpensim_csv(source, usecols=selected, chunksize=int(d.get("chunksize", 25000)),
                         encoding=d.get("encoding", "utf-8"), delimiter=d.get("delimiter", ","),
                         low_memory=False)
    total = 0
    for i, chunk in enumerate(reader):
        out = output_dir / f"part-{i:05d}.parquet"
        chunk.to_parquet(out, index=False, compression="snappy")
        total += len(chunk)
        print(f"{out.name}: {len(chunk):,} rows; cumulative {total:,}")
    print(f"Finished: {total:,} rows written to {output_dir}")

if __name__ == "__main__":
    main()
