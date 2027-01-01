# Limitations, risk register and Version 2.0 research roadmap

## V1 release decision

Document the independent simulation, report all failed acceptance gates, and keep the trained profile unchanged. This is a portfolio research prototype, not a validated monitoring product.

| Limitation or risk | Evidence / impact | Proposed V2 investigation |
|---|---|---|
| Legitimate operating variation triggers alarms | Raw AE 2.52 episodes/100h in both operator and PAT; AND operator 1.0435 | Analyze alert contributions near intentional interventions; compare distributions by strategy and process stage |
| Slow coolant detection | Median 6.4h primary, 6.3h confirmation | Compare temperature, cooling-control and metabolic trajectories; time-aware features |
| Substrate and base event misses | 2 primary misses; 5 confirmation misses across these types | Diagnose where scores remain below limits and whether compensatory responses mask changes |
| Retrospective lack of specificity | 5/15 normal batches flagged | Strategy-conditioned batch PCA; robust summary features; calibration across separate normal batches |
| Limited batch count | 15 normal, 10 faulty clusters; only 2 per fault type | Design larger, balanced campaigns and prespecify confidence/precision goals |
| Fault conditions restricted | All new faults under recipe; fixed 230h native windows | Vary onset/duration/severity, control mode and variable-duration runs, compound disturbances only if supported |
| Simulation-to-production gap | No real production measurements | Seek authorized plant data with sensor calibration, missingness and expert fault review; separate study |
| Explanations not causal | Local importance/reconstruction contribution | Controlled interventions or designed experiments, subject-matter adjudication |
| Replay vs live service | Offline scoring; UI reveals prefix | Only after domain/security review: streaming architecture, schema contracts, resilience and monitored deployment |

## Proposed sequence

1. **Exploration** (V1 validation now considered seen): review false alarms, score distributions, transition contributions, data drift metrics and operating strategy/tick context. Analyze distinct batches, not row-random hypothesis tests.
2. **Development:** create an explicitly labeled V2 development cohort. Consider strategy-conditioned golden reference or stage-aware residual normalization; robust training and alarm persistence; compare against unchanged V1. If using identifiers/strategy for routing, require reliable causal operator context, not inferred future status.
3. **Normal calibration:** allocate entirely separate normal batches to determine limits and persistence. Predefine allowable burden, coverage, and detection metrics. Freeze model/hyperparameters, code version and manifests.
4. **New validation:** generate a different genuine independent cohort with fresh seeds and predefined strategy/fault coverage; keep labels separate before prediction. Evaluate aggregate and subgroup burden, detection latency, event complementarity and batch-level uncertainty.
5. **Report:** compare V1 vs V2 on the same new cohort without altering either policy after viewing results. Treat selecting a new winner as a developmental choice requiring a further independent study if used for qualification.

Avoid altering V1 thresholds to pass the current cohort, excluding inconvenient batches, using row-level bootstrap, claiming percent probability from anomaly score, or reporting the 20/20 descriptive union as a tested alarm policy.
