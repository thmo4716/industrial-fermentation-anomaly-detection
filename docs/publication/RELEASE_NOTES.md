# v1.0.0 — Research monitoring prototype

**Draft for GitHub release after publication review.**

An end-to-end analysis and replay pipeline for the IndPenSim industrial penicillin simulation, combining process science, statistical monitoring and unsupervised ML.

## Included

- Validated ingestion, whole-batch partitions, train-only golden reference and causal features.
- Statistical and ML comparisons, validation-calibrated thresholds and alarm persistence.
- Primary raw dense AE, separate three-member AND confirmation, recipe diagnostic, completed-batch PCA.
- Immutable inference, historical replay checks, transition attribution and read-only Streamlit dashboard.
- Independent simulator evaluation with per-strategy and per-disturbance results, batch-clustered uncertainty, explicit failed gates, model cards and reproducibility documentation.

## Independent results

25 new simulated batches, 28,750 observations, 20 fault windows. Primary detected 18/20 events; confirmation detected 15/20; median detection latency among detected events was 0.4 hours. AND reduced normal alarm episodes by 67.2% relative to the primary; operator alarm frequency narrowly exceeded the research criterion. Primary aggregate and subgroup burden exceeded budgets; retrospective PCA flagged 5/15 normal batches (above the 20% limit). **Full research qualification was not achieved.** All model configurations remain frozen.

The observed descriptive union of primary and confirmation detected 20/20 windows; this was not a calibrated or validated OR policy. No real production qualification, process-control authority or batch release use. Data and fitted artifacts are not distributed. The independent cohort's provenance is attested and checked for obvious reuse, not externally verified.

## Next research milestone

Diagnose strategy-specific false alarms and potential drift, evaluate stage/strategy-conditioned models, and validate V2 on a separate, prospectively designed simulation cohort.
