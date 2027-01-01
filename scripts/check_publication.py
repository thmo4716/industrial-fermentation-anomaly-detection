"""Read-only integrity and internal-consistency audit of V1 publication snapshots.
Does not load models, re-run inference, modify files, or establish source rights.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs" / "publication"
RESULTS = DOCS / "results"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def json_file(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def csv_file(name):
    with (RESULTS / name).open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def number(row, key):
    return float(row[key])


def near(a, b):
    return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-10)


def truth(value):
    require(value in ("True", "False"), f"Unexpected boolean: {value}")
    return value == "True"


def audit():
    hashes = json_file("sha256.json")
    expected = {p.name for p in RESULTS.iterdir() if p.suffix in (".csv", ".json") and p.name != "sha256.json"}
    require(set(hashes) == expected, "Missing/unexpected snapshot file")
    for name, digest in hashes.items():
        require(hashlib.sha256((RESULTS / name).read_bytes()).hexdigest() == digest, f"Snapshot digest mismatch: {name}")
    cohort = json_file("cohort_summary.json")
    require(cohort["normal_batches"] == 15 and cohort["fault_batches"] == 10 and cohort["rows"] == 28750, "Unexpected cohort")
    require((15 + 10) * cohort["rows_per_batch"] == cohort["rows"], "Observation totals differ")
    require(near(cohort["sampling_interval_hr"] * cohort["rows_per_batch"], cohort["duration_hr"]), "Time-grid totals differ")
    online = {r["candidate"]: r for r in csv_file("independent_online_summary.csv")}
    groups = csv_file("independent_normal_by_strategy.csv")
    bytype = csv_file("independent_fault_by_type.csv")
    gates = {r["candidate"]: r for r in csv_file("acceptance_report.csv")}
    summary = json_file("acceptance_summary.json")
    expected_events = {"raw_dense": 18, "vote_and": 15, "recipe": 8}
    require(set(online) == set(expected_events), "Unexpected monitoring channels")
    for name, expected_events_n in expected_events.items():
        row = online[name]
        grp = [x for x in groups if x["candidate"] == name]
        typ = [x for x in bytype if x["candidate"] == name]
        require({x["group"] for x in grp} == {"operator", "pat", "recipe"} and len(grp) == 3, f"Normal groups: {name}")
        require(len(typ) == 5 and sum(number(x, "events") for x in typ) == 20, f"Fault types: {name}")
        require(sum(number(x, "new_alarm_events") for x in typ) == number(row, "new_episode_events") == expected_events_n, f"Event counts: {name}")
        require(number(row, "total_events") == 20 and number(row, "already_active_events") == 0, f"Window count: {name}")
        total_rows = sum(number(x, "eligible_rows") for x in grp)
        active_rows = sum(number(x, "alert_rows") for x in grp)
        hours = sum(number(x, "monitored_hours") for x in grp)
        episodes = sum(number(x, "episodes") for x in grp)
        require(hours == 3450 and total_rows == 17250, f"Exposure: {name}")
        require(episodes == number(row, "normal_episodes") and near(episodes/hours*100, number(row, "normal_episodes_per_100h")), f"Episode rate: {name}")
        require(near(active_rows / total_rows, number(row, "normal_alert_row_fraction")), f"Alert fraction: {name}")
        require(number(row, "normal_coverage") == number(row, "fault_coverage") == 1, f"Coverage: {name}")
        if name in gates:
            gate = gates[name]
            normal_ok = number(row,"normal_coverage") >= .9 and episodes/hours*100 <= 1 and active_rows/total_rows <= .01
            strategy_ok = all(number(x,"coverage") >= .9 and number(x,"episodes_per_100h") <= 1 and number(x,"alert_row_fraction") <= .01 for x in grp)
            new_ok = expected_events_n/20 >= (.8 if name=="raw_dense" else .5)
            require(truth(gate["normal_budget_pass"]) == normal_ok and truth(gate["strategy_budget_pass"]) == strategy_ok and truth(gate["new_event_pass"]) == new_ok, f"Gate mismatch: {name}")
            require(near(number(gate,"new_event_fraction"), expected_events_n/20), f"Gate event rate: {name}")
            require(truth(gate["cohort_size_pass"]) and truth(gate["fault_coverage_pass"]), f"Cohort/coverage gate: {name}")
            require(truth(gate["research_gate_pass"]) == (normal_ok and strategy_ok and new_ok) == False, f"Overall gate: {name}")
    retro = csv_file("retrospective_summary.csv")
    require(len(retro) == 1, "Retrospective summary row count")
    retro = retro[0]
    require(number(retro,"normal_flagged_batches") == 5 and number(retro,"fault_flagged_batches") == 9, "Retrospective flags")
    require(summary["retrospective_gate_pass"] is False and summary["cohort_size_pass"] is True, "Retrospective/cohort gates")
    require(near(summary["retrospective_normal_flag_fraction_all"], 5/15) and near(summary["retrospective_fault_flag_fraction_all"], 9/10), "Retrospective rates")
    comp = json_file("event_complementarity.json")
    require([comp[k] for k in ("both","primary_only","confirmation_only","neither","post_hoc_union")] == [13,5,2,0,20], "Complementarity changed")
    require(json_file("replay_summary.json")["passed"] == 68, "Replay summary")
    ci = csv_file("cluster_bootstrap_ci.csv")
    require(len(ci) == 6 and all(number(x,"lower") <= number(x,"upper") and int(x["clusters"]) in (10,15) for x in ci), "Bootstrap interval structure")
    # Resolve local Markdown links. Phase docs intentionally belong to the existing local repo.
    for md in [ROOT/"README.md", *DOCS.rglob("*.md")]:
        for dest in re.findall(r"\]\(([^)]+)\)", md.read_text(encoding="utf-8")):
            if dest.startswith(("http:", "https:", "#")):
                continue
            target = (md.parent / dest.split("#",1)[0]).resolve()
            require(target.exists(), f"Broken local link: {md.name}: {dest}")
    print(f"PASS: {len(hashes)} snapshot fingerprints, cohort counts, online rates, strategy/event gates, retrospective results, complementarity and publication links.")
    print("V1 status: full research acceptance NOT MET. This check does not rerun inference or prove independence.")


def git_audit():
    """Conservative current-tracked/index check, not a full history/secret scanner."""
    proc = subprocess.run(["git","ls-files","-z"], cwd=ROOT, capture_output=True, check=True)
    tracked = [s.decode("utf-8", errors="replace") for s in proc.stdout.split(b"\0") if s]
    flags = []
    private_prefixes = ("data/", "reports/", "outputs_validation", "outputs_pilot", "native_mat/", "source_exports/", "independent_working", "indpensim/")
    private_extensions = {".mat",".joblib",".pkl",".pickle",".keras",".h5",".hdf5",".parquet",".npz",".zip",".7z",".log",".m"}
    for name in tracked:
        p = ROOT / name
        low = name.lower().replace("\\", "/")
        if low.startswith(private_prefixes) or p.suffix.lower() in private_extensions or p.name.startswith(".env") and p.name != ".env.example":
            flags.append(f"Review potentially private/generated: {name}")
        if p.is_file() and p.stat().st_size > 5*1024*1024:
            flags.append(f"Review file >5 MiB: {name}")
        if p.suffix==".ipynb" and p.is_file():
            try:
                nb=json.loads(p.read_text(encoding="utf-8"))
                if any(c.get("outputs") for c in nb.get("cells",[])):
                    flags.append(f"Review executed notebook: {name}")
            except (ValueError,OSError):
                flags.append(f"Unreadable notebook: {name}")
    # Detect tracked files matching current ignore rules, including staged names.
    ignored = subprocess.run(["git","ls-files","-ci","--exclude-standard","-z"],cwd=ROOT,capture_output=True,check=True)
    for item in ignored.stdout.split(b"\0"):
        if item:
            flags.append("Tracked but ignored: "+item.decode("utf-8",errors="replace"))
    if flags:
        print("\n".join(sorted(set(flags))))
        raise ValueError("Git audit flagged paths for manual review; do not push yet.")
    print(f"PASS: conservative current tracked-file audit ({len(tracked)} paths). Manually inspect content and full history before publishing.")


if __name__ == "__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--git-audit",action="store_true")
    args=ap.parse_args()
    try:
        audit()
        if args.git_audit:
            git_audit()
    except (OSError,ValueError,KeyError,subprocess.CalledProcessError) as exc:
        print(f"FAIL: {exc}",file=sys.stderr)
        sys.exit(1)
