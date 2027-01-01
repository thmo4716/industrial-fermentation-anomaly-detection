"""Verify the frozen experimental splits against the processed dataset."""
import argparse
from pathlib import Path
import pandas as pd
from src.features.preprocessing import load_yaml, read_phase1

def make_splits(df, cfg):
    batch = df.groupby("batch", as_index=False).agg(
        control=("control","first"),pat=("pat","first"),fault_batch=("fault_batch","first"))
    ids = set(batch.batch)
    groups = {}
    for name, spec in cfg["groups"].items():
        for b in spec["ids"]:
            if b in groups:
                raise ValueError(f"Duplicate group batch: {b}")
            groups[b] = name
            row = batch.loc[batch.batch.eq(b)]
            if len(row)!=1 or any(row.iloc[0][k]!=spec[k] for k in ["control","pat","fault_batch"]):
                raise ValueError(f"Unexpected operating group for batch {b}")
    if set(groups)!=ids:
        raise ValueError("Group assignments do not cover batches")
    batch["group"] = batch.batch.map(groups)
    for experiment, partitions in cfg["experiments"].items():
        assignments = {}
        for role, members in partitions.items():
            for b in members:
                if b in assignments:
                    raise ValueError(f"Duplicate partition batch in {experiment}: {b}")
                if b not in ids or ((groups[b]=="fault") != (role=="fault_test")):
                    raise ValueError(f"Invalid partition assignment: {experiment}/{role}/{b}")
                assignments[b] = role
        if set(assignments)!=ids or not partitions.get("train") or not partitions.get("validation"):
            raise ValueError(f"Incomplete split: {experiment}")
        batch[f"split_{experiment}"] = batch.batch.map(assignments)
    return batch

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--project",default="config/project_config.yaml")
    p.add_argument("--features",default="config/feature_config.yaml")
    p.add_argument("--splits",default="config/split_config.yaml")
    args = p.parse_args()
    f = load_yaml(args.features)
    df = read_phase1(load_yaml(args.project),f)
    assignments = make_splits(df,load_yaml(args.splits))
    out = Path(load_yaml(args.project)["data"]["inspection_dir"])
    out.mkdir(parents=True,exist_ok=True)
    assignments.to_csv(out/"phase2_batch_splits.csv",index=False)
    print(assignments.groupby(["group","split_A","split_B"]).size().to_string())
    print("Saved",out/"phase2_batch_splits.csv")

if __name__=="__main__":
    main()
