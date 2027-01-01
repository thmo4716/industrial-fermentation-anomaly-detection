# Phase 5 — Ensemble monitoring, explainability, alarm management and model selection

## Purpose and reviewed evidence

Phase 4 successfully fit and evaluated 26 models (with optional LSTM). The
reviewed real IndPenSim Experiment B results motivate the fixed Phase 5 candidate
set. Rates are normal alarm episodes per 100 eligible hours, and event detection
means overlap with provisional simulator fault windows.

| Phase 4 model (B) | Detected / 21 | New-onset windows | Normal alarm rate |
|---|---:|---:|---:|
| Common residual PCA | 13 | 13 | 0.643 |
| Common residual dense autoencoder | 16 | 16 | 0.263 |
| Native residual One-Class SVM | 19 | 17 | 0.701 |
| Raw dense autoencoder | 18 | 18 | 0.491 |
| Common residual One-Class SVM | 18 | 18 | 0.614 |
| Common residual LSTM | 15 | 15 | 0.530 |
| Native residual PCA | 19 | 19 | 1.140 |

The equal-weight core has **one PCA vote, one common-residual dense AE vote,
one native-residual SVM vote**. The common-variable dense AE is the low-burden
candidate; native SVM is a sensitivity challenger; PCA anchors interpretability.
Raw dense, common SVM, other statistical/ML baselines, forest and optional
LSTM are stand-alone comparators, not duplicate votes. Univariate remains
a comparator and recipe conformance is a distinct diagnostic; recipe flags
do not trigger ensemble warnings. Completed-batch PCA is evaluated separately
using the frozen retrospective benchmark. No estimator, Phase 2 scaler, or
Phase 3/4 alarm threshold is re-fit.

These candidates were chosen after seeing the Phase 3/4 benchmark, so
**Phase 5 is exploratory research**, even though ensemble thresholds use normal
validation exclusively. Do not report it as a blind independent validation;
do not optimize using evaluation outputs. The final chosen model/policy needs
new, independent simulated or authorized production batches. New-batch ingestion
and a confirmatory experiment are not included; the existing repository only
contains the original simulated population.

## Installation (Windows/Anaconda Prompt)

1. Download the ZIP and extract its contents directly into the existing
   industrial-fermentation-anomaly-detection repository root, merging
   src, config, docs, notebooks, tests directories. The extension
   does not replace any earlier file. It contains no raw data or trained models.
2. Activate the **same environment used to fit Phase 4**:

       conda activate indpensim

   No additional packages are required beyond Phase 4 (numpy, pandas, pyarrow,
   PyYAML, scikit-learn, joblib, threadpoolctl, JupyterLab, matplotlib).
   Do not upgrade existing dependencies. TensorFlow is not invoked by Phase 5:
   the optional LSTM comparator uses already-materialized frozen scores.
3. Confirm the directories data/features/phase2, data/models/phase3,
   data/models/phase4 and both earlier evaluation folders exist.
   The --provisional-events option must have been used in earlier evaluations.
   Keep the previous manifests and every local score Parquet. The uploaded
   CSV summaries alone cannot run this extension.
4. From the project root run:

       python -m unittest discover -s tests -p "test_phase5*.py" -v
       python -m src.ensemble_monitoring.pipeline calibrate

   This reads only predecessor train/validation *score values* during calibration.
   For provenance it checks and fingerprints earlier evaluation bytes as well,
   without ingesting their scores/labels as ensemble fitting inputs.
   It writes data/models/phase5 and leaves previous artifacts untouched.
5. Launch:

       jupyter lab

   Execute notebooks/16_ensemble_calibration.ipynb for B then A. Review
   coverage, grid feasibility, configured persistence, selected limits, and
   budget compliance. An infeasible policy is omitted, not silently forced.
   Zero alerts on a small validation set may signal a conservative policy.
   Retain configuration unless a genuine correctness issue is demonstrated
   **before** benchmark evaluation. Do not change core membership or thresholds
   based on viewed benchmark results.
6. When the development review is satisfactory, run once:

       python -m src.ensemble_monitoring.pipeline evaluate

   The same YAML is used automatically for both steps, including when earlier
   Phase 4 was fit with the LSTM config. Optional LSTM comparators are discovered
   from the frozen Phase 4 manifest; absence in both A/B is explicitly recorded.
   No --overwrite or --provisional-events switch exists in Phase 5.
   The benchmark automatically computes the already-reviewed provisional events.
   A completed output directory is never overwritten. Staging directories
   are atomically published only after success. If a failed run leaves staging
   artifacts, keep the original frozen outputs and diagnose the error; do not
   delete or regenerate completed evaluations.
7. Execute notebooks 17, 18, and 19; change EXPERIMENT to A to review both.
   In 17 choose a fitted POLICY (default rank fusion). If a policy was not
   feasible, the notebook chooses an available one or reports none. In 18
   inspect alarm transitions and rank diagnostics. In 19 compare own and joint
   coverage, alarm frequency, unique new onsets and latency.

## Approach

### Calibration and causal voting

Every predecessor score row is aligned by batch, tick, and elapsed hours
against authoritative Phase 2 metadata, with exact split/label agreement,
one row per time key, finite scores on eligible observations, and frozen
alert state validation. Train, validation and test assignments must match
frozen fit and calibration batch lists. Only feature-score fields and existing
alerts enter the ensemble. Fault metadata is reserved for validation
exclusions and benchmark reporting.

- OR: any one frozen alert; majority: at least two; AND: all three.
- Each vote is already a persisted detector alert. Additional persistence is
  selected on a predeclared normal-validation grid, in ascending order.
- Fusion: for each member compute max(score / its frozen positive limit).
  For PCA this combines T² and SPE by maximum ratio. Train-only empirical CDF
  maps each ratio to a percentile (right-continuous, ties share rank).
  Equal-weight mean is the combined score. Using the normal validation
  percentile grid (higher quantile), select first threshold/persistence pair
  satisfying the budgets. Strict exceedance is required; a saturated
  threshold of 1 is rejected. These scores are ranks, not fault probabilities.
- All three detector rows must be eligible to vote or fuse. Missing support
  is unavailable, not a zero vote for purposes of model performance.
- Managed warnings must meet both existing budgets (≤1 episode/100 eligible
  hours and ≤1% alerted eligible rows) and ≥90% coverage on normal validation.
  Critical and warning rows are counted as alerts; advisory rows are not.
  The clearing lag is included in budget calculation. The 90% minimum and
  persistence/clear parameters are new Phase 5 design choices, not historical
  process acceptance limits. If no calibration is feasible the policy is
  listed in infeasible_policies with no output model for that policy.

### State machine

Normal: eligible with no evidence. Advisory: evidence (a component vote
or a policy candidate) before/without a confirmed warning. Warning: the
selected candidate persists for its configured consecutive samples. Critical:
a warning with all three component votes persisting for three consecutive
warning rows. Critical remains latched until a warning clears (three consecutive
candidate-false eligible samples; the third sample is no longer alerted).
Unsupported rows, time gaps, or batch boundaries reset all state, without
carrying alarms across batches. No look-ahead, future values, or fault labels.
End-of-batch/gap/unsupported episode terminations are right-censored, not
validated recoveries. The original single-model comparators keep their
historical alarms (no new clear lag or severity imposed), so their metrics
represent the alternative operating policy. The ensemble policy is managed;
a single-model research lead retains its original alarm logic, rather than
being silently assigned ensemble severity.

At each ensemble warning onset or critical escalation, export exact same-time
component score-to-limit ratios and component alert states, PCA T²/SPE signed/
nonnegative additive parts and dense AE reconstruction MSE additive parts.
Recompute scores with frozen fitted models at the transition and verify
agreement with stored scores. SVM optional local replacement measures score
drop when each feature is replaced individually by its normal training
center; this is not additive or a causal attribution. Signed golden-batch
z deviations from the core residual whitelist provide physical context
(actual, median, reference scale); diagnostics must be interpreted by a
process expert. Top-K contribution values are ranked by absolute value,
but retain sign. No SHAP or causal root-cause claim. These explanations are
for managed ensemble warning/critical transitions, not all single-model
signals (prior Phase 3/4 component explanations stay available).
Only load trusted original local joblib artifacts; deserialization can execute
code. Model hashes, prior-source hashes, and exact numpy/scikit-learn/joblib
versions are verified before recomputing predictions. Phase 5 will not load
LSTM estimators or retrain any model.

### Benchmark and selection

Compare all feasible policies and configured stand-alone candidates on their own
eligible support, plus their common eligible intersection (excluding separate
recipe diagnostics). Restrict original flags and starts on the complete time
grid: do not restart persistence, or manufacture event starts during masking.
This common support includes optional LSTM warm-up when the LSTM is available,
so joint values may differ from own coverage. The table includes both.
Events use the original provisional simulator labels; overlaps and new onsets
are not identical (already-active events can overlap a new onset). Median
latency is conditional on detected windows, not the same-event paired median.
Counts are nested within 10 faulty batches, not independent Bernoulli trials.
The per-window table and pairwise new-onset complementarity compare the same
support; pairwise union is a hypothetical coverage diagnostic, **not** the
performance of a calibrated ensemble.

Research screening: normal-validation pass, own-support benchmark normal
alarm/coverage budgets, own fault coverage ≥90%, joint normal/fault coverage
≥90%, at least one scorable and newly alarmed window. Qualified candidates rank
by number of new-onset windows (descending), normal alarm episodes per 100
jointly eligible hours (ascending), overlap count (descending), median
detected latency (ascending), then candidate ID. The benchmark screening
and ranking use test outcomes deliberately for exploratory model selection;
no threshold fitting occurs here. If no candidate qualifies, no lead is
recommended. B is the preferred research operating population, with A separately
ranked for cross-strategy insight. Batch monitoring remains a separate PCA
candidate; no forced fusion of online and retrospective decisions.

## Output contract

All files are under data/models/phase5/; no Phase 1–4 files are modified.

Calibration:
- manifest.json: config, code/runtime, predecessor and generated file hashes,
  active/skipped models, train/validation batches, frozen feasible policies.
- calibration_grid.csv, validation_summary.csv: selected policies,
  all candidate grid rows, comparator and ensemble normal performance.
- A/, B/: training CDF arrays (rank_references.npz), policies.json,
  validation_component_scores.parquet, each feasible policy's
  validation_scores.parquet, validation_alarm_episodes.csv.
  No held-out score values are exported by calibration.

Evaluation (evaluation/):
- manifest.json: frozen calibration-manifest fingerprint, code/runtime and
  output hashes (prior evaluations did not hash every score table initially;
  Phase 5 binds the predecessor bytes observed at its own calibration).
- benchmark_summary.csv, joint_support_summary.csv (own and shared support);
  group_metrics.csv (process group and split).
- event_metrics.csv (own and joint event rows), event_complementarity.csv,
  unique_events.csv.
- selection_report.csv, research_recommendation.json;
  retrospective_benchmark.csv (frozen Phase 3/4 completed batch models).
- alarm_episodes.csv, severity_summary.csv, transition_evidence.csv,
  feature_contributions.csv, reference_diagnostics.csv.
- A/, B/: component_scores.parquet, each feasible policy's scores.parquet
  and alarm_episodes.csv.

## What to share next

After calibration, upload calibration_grid.csv, validation_summary.csv,
Phase 5 manifest.json, and notebook 16 before evaluation if any policy
appears infeasible, saturated, or too conservative. After evaluation share
the root evaluation CSV/JSON files above and notebooks 17–19 (ZIP is fine).
No large Parquet is needed for initial review. Keep all local models and
config source frozen. Commit source/config/docs/tests/notebooks and selected
aggregates, not source data or generated estimator/output trees. This is
not validated GMP, batch release, or autonomous plant control software.
