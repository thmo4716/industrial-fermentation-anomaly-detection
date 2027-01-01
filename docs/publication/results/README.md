# Aggregate results snapshot

Public-facing, compact copies/aggregations of the reviewed local reports. No sensor-level telemetry, batch identifiers, seeds, per-window truth rows, raw scores, fitted weights or local paths are included. Review rights before publishing this directory.

| File | Evidence / transformation |
|---|---|
| cohort_summary.json | Reviewed 25-batch campaign plan/run log, original processed count |
| independent_online_summary.csv | Phase 6 benchmark_summary.csv, own support rows only, selected columns |
| independent_normal_by_strategy.csv | Phase 6 group_metrics.csv, own support normal-group rows only |
| independent_fault_by_type.csv | Phase 6 event_metrics.csv joined to campaign fault code, aggregated by model/type (without IDs) |
| historical_benchmark.csv | Phase 5 benchmark_summary.csv, Experiment B selected candidates and metrics |
| event_complementarity.json | Matched Phase 6 event keys, counts of new onsets in primary/confirmation; aggregate only |
| acceptance_report.csv, acceptance_summary.json | Original reviewed Phase 6 outputs; retain failed gates |
| cluster_bootstrap_ci.csv | Original Phase 6 batch-clustered percentile intervals |
| retrospective_summary.csv | Original Phase 6 completed-batch aggregate metrics |
| replay_summary.json | Two original historical parity tables, aggregate checks |
| sha256.json | SHA-256 of other CSV/JSON snapshot files; integrity of snapshot copies, not cryptographic proof of source authenticity |

Source location in original local project: data/models/phase5/evaluation/ and data/models/phase6/runs/independent-01/validation/. Original per-row reports and frozen manifests remain private. Historical Phase 5 benchmark is exploratory. Own and joint support coincide for primary and confirmation in this independent cohort. Aggregate snapshots use original fractions (0–1) with decimal rounding only for selected tables; docs format percentages. Blank latency means no detected event, not zero latency. Do not treat the event union as a calibrated OR policy.

Run `python scripts/check_publication.py` from repository root to check file integrity and internal metric consistency. This is a static report check, not model validation.
