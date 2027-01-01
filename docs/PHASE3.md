# Phase 3 — Statistical process monitoring

Drop-in extension for the existing local IndPenSim project. Reads Phase 2
Parquet blocks and metadata; no raw CSV or Phase 2 file is overwritten.
This ZIP contains code, documentation and notebooks, not generated scores,
trained models or original data.

## 1. Installation and execution (Windows Anaconda Prompt)

Extract the ZIP to a temporary folder. Merge the extracted config, src,
notebooks, tests and docs folders into corresponding existing repository
folders. Do not replace whole folders. Compare any same-name Phase 3 files
before replacing.

```cmd
conda activate indpensim
cd /d "C:\Users\moone\OneDrive\Desktop\Root\DS_projects\Penicillin batch fermentation\industrial-fermentation-anomaly-detection"
python -c "import pandas,numpy,pyarrow,yaml,matplotlib; print('Dependencies OK')"
python -m unittest discover -s tests -p "test_phase3*.py" -v
```

If imports are missing, run python -m pip install -r requirements.txt.
No new dependency is required. The tests include a small synthetic Phase 2
integration fixture using your existing Phase 2 modules; they do not use
your measured process data or modify existing generated files.

Check data/features/phase2/manifest.json and the Phase 2 directories.
If Phase 2 succeeded, do not rerun it.

### Fit and calibrate (development only)

```cmd
python -m src.monitoring.pipeline fit
jupyter lab
```

Open notebooks 07–10 in order. They read development scores only
(training and normal validation). Change EXPERIMENT from A to B and
rerun to compare. Model JSON records features, fitted parameters,
calibration batches and limits. Review feasibility, coverage, variance
captured, validation alarms and contributions before testing.

If you deliberately revise development parameters, run
python -m src.monitoring.pipeline fit --overwrite **only BEFORE held-out
evaluation**. The Phase 3 output is replaced transactionally, Phase 2
stays unchanged. Do not tune based on test performance.

### Final held-out evaluation (explicit, only after freezing)

```cmd
python -m src.monitoring.pipeline evaluate
```

Alternatively, for **exploratory** candidate fault-event metrics (fault
semantics not yet independently verified), choose this *instead*:

```cmd
python -m src.monitoring.pipeline evaluate --provisional-events
```

The latter includes all standard test metrics as well. Choose only one
command. Held-out evaluation is not overwritten or automatically rerun.
A fit refuses overwrite when an evaluation directory exists.
Frozen model JSON hashes, configuration and required input file hashes
must match the development fit. This guards accidental changes, not
malicious modifications. Open notebook 11 after evaluation.

## 2. Six model families, two experiments (12 fits)

| Model | Experiment A candidates | Experiment B candidates |
|---|---:|---:|
| Univariate reference envelope | 13 | 15 |
| Recipe conformance | 7 | 5 |
| Raw PCA | 20 | 20 |
| Native standardized residual PCA | 13 | 15 |
| Common-variable standardized residual PCA | 13 | 13 |
| Retrospective batch PCA | up to 11 | up to 11 |

First five operate at the current timestamp without using future
measurements. Last model operates on completed batches only. Counts
are expected from real Phase 2 audits, before any additional complete-case
constant exclusions. Column eligibility comes from Phase 2 train-only
scalers; raw candidate names come from the Phase 2 manifest.
Common residuals are the A/B intersection of retained z residuals.
A native and common variants may be identical. Recipe channels are those
with all three residual representations excluded as constant/near-constant;
this is a conformance candidate definition, not documentation of physical
setpoints or mechanisms.

### Rules and recipe monitoring

Univariate channel score: distance outside the training empirical 5th–95th
percentile envelope divided by frozen positive Phase 2 reference scale,
zero inside. Global score is maximum channel score. The reference is
a descriptive envelope, not a confidence interval or validated alarm limit.

Recipe channel score: absolute distance from training median divided by
maximum of time-dependent Phase 2 scale, maximum absolute supported
training residual, optional engineering tolerance (default zero) and
positive numerical floor. Recipe alarm threshold is at least 1.0.
All rows missing required channels or reference support are unscorable.
Optional recipe.absolute_tolerances uses aliases and original units; no
validated engineering tolerances have been established. The default
normalization is a research rule, not an approved process specification.

### PCA

For each selected block, recompute mean and SD on complete training rows
only, then fit SVD to standardized training matrix. Save centering,
scales, loadings and eigenvalues in JSON. Default variance target is
90%, caps 12 online and 5 retrospective components, numerical rank guard,
and at least one nonzero residual direction when rank permits. The cap
may prevent meeting the target; report actual fraction.

For standardized row x, retained loadings P, retained eigenvalues λ and
component scores t = xP:

- T² = sum(t_i² / λ_i).
- SPE = ||x − tPᵀ||².
- T² signed variable contribution = x_j [t diag(1/λ) Pᵀ]_j.
  Contributions sum to T² and may be negative; rank by absolute magnitude.
- SPE contribution = squared per-feature residual; sums to SPE.
- Rule score = maximum channel score (not additive).

Export top five contributions at the first persistent alert of each
episode for each score, with complete contribution sum for audit.
Rules' full contribution sum is not the maximum used for alarming.
No contribution proves causal fault origin. Contribution reports may be
empty if there are no alerts.

### Retrospective PCA

Predeclared 11 candidate variables represent duration, cumulative sugar
feed, DO dynamics, respiration, pH/temperature variability, control demand
and vessel volume. Training-only constant exclusion may reduce count.
Exclude penicillin outcomes, fault labels, IDs, split/group and context.
Fit fewer candidate columns than independent training batches, cap at
five PCs. Training A has 20 independent batches, validation only five.
No persistence applies to one-row-per-completed-batch scoring.

### Calibration and persistence

Choose thresholds on normal validation using a fixed common quantile
grid. T²/SPE get separate empirical limits at the same quantile, with
strict exceedance of either (OR). Require three consecutive eligible
observations to alert. At 12-minute resolution three samples represent
0.6 h sampled coverage, a span of 0.4 h from first to third observation.
The alarm begins at the third observation, never backdated. Reset on
nonexceedance, missing observation, unsupported reference, gap or batch
boundary. No latching or hysteresis. Rule models have a single score.

Select lowest grid candidate satisfying both research alarm budgets:
at most 1 new persistent episode per 100 eligible monitoring hours
and at most 1% of eligible samples persistently alerted. For batch PCA,
flag no more than 20% of eligible validation batches (one A batch out of
five). Strict exceedance and quantile 1.0 provide a conservative fallback.
These budgets are initial assumptions, not validated industrial limits;
zero validation alarms does not establish fault sensitivity. Pooled
observations are autocorrelated; no nominal significance level is claimed.
Training residuals are optimistic because training reference includes
those batches; validate out of sample and consider cross-fitted or
leave-one-batch-out references later.

### Held-out reporting

Report coverage explicitly rather than substituting zero for unsupported
scores. Compare model performance within operating groups; A's
cross-strategy test deliberately creates distribution shift. B pools normal
strategies, not strategy-specific reference models. Compare common residuals
on shared scorable time intervals and mutually held-out batches, since
A/B horizons and held-out normal batches differ. The matched_common_metrics.csv
report compares original alert states and episode starts on jointly scorable
rows of mutually held-out batches, without restarting persistence. Default evaluation reports
alert episodes per 100 eligible hours, alerted-row fraction and flagged
batch fraction by split/group. For normal groups these describe false
alarms. For fault groups these are alert burden, not fault sensitivity.
A fault batch ever flagged may have been flagged before disturbance.

Optional provisional event metrics extract contiguous positive
fault-reference intervals on the full grid, including unscorable rows.
Report interval coverage, any active alert inside interval, a new episode
inside interval, already-active alarm at onset, and latency from onset to
first alert if any. Already active = zero latency but separately reported,
not a new event detection. Report hit rates among scorable and all events.
Pointwise precision, recall and F1 exclude unscorable rows and use candidate
fault-reference labels. Non-active fault-batch alerts may reflect post-fault
recovery rather than false alarms. Label semantics remain unverified.
Fault schedules are known from Phase 1: this is a modeling holdout, not
a truly blind external benchmark.

## 3. Output contract

```text
data/models/phase3/
  manifest.json
  development_summary.csv
  A/ and B/
    univariate/, recipe/, raw_pca/, residual_pca/,
    common_residual_pca/, batch_pca/
      model.json
      calibration_grid.csv
      scores.parquet
      split_metrics.csv
      batch_metrics.csv
      contributions.csv
  evaluation/                  # only after explicit evaluate
    manifest.json
    test_summary.csv
    matched_common_metrics.csv
    A/ and B/<model>/
      scores.parquet
      split_metrics.csv
      batch_metrics.csv
      contributions.csv
      provisional_fault_events.csv          # optional, online only
      provisional_event_summary.json       # optional, online only
      provisional_point_metrics.csv        # optional, online only
```

Do not commit generated scores/models. Add data/models/ to the existing
.gitignore if absent and check git status --short. Commit code, YAML,
docs, tests and selected notebook outputs; review size and privacy.

Share development_summary.csv, the fit manifest, four saved development
notebooks and selected calibration grids before test evaluation.
After explicit frozen evaluation, share test_summary.csv, matched_common_metrics.csv, evaluation
notebook, and provisional event summary JSONs if generated. No large
Parquet uploads needed.
