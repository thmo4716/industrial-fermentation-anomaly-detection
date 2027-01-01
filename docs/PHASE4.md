# Phase 4 — Machine learning anomaly detection

Drop-in extension for the existing IndPenSim repository. Requires the reviewed
Phase 2 feature tables (including the targeted 25% acid/heating-flow floors)
and the frozen Phase 3 fit **and evaluation**. No Phase 1–3 source/configuration
or generated output is replaced. Preserve both Phase 3 baseline and corrected
artifacts. Do not copy synthetic data or generated models into this repository.

## 1. Research questions and reviewed benchmark

Phase 3 Experiment B (normal test: 15 batches; fault test: 10 batches, 21
provisional labeled windows) established these benchmarks:

| Statistical detector | Fault windows overlapped | New alert within window | Normal episodes / 100 eligible hours | Median detected-window latency |
|---|---:|---:|---:|---:|
| Univariate | 20/21 | 18/21 | 1.110 | 24 min |
| Recipe conformance | 6/21 | 6/21 | 0 | 24 min |
| Raw PCA | 14/21 | 14/21 | 0.722 | 126 min |
| Native residual PCA | 19/21 | 19/21 | 1.140 | 24 min |
| Common residual PCA | 13/21 | 13/21 | 0.643 | 24 min |

Retrospective B PCA flagged 10/10 fault batches and 2/15 normal batches.
On the common-variable matched normal population, A/B PCA episode rates
were 1.148/0.618, respectively. These are reviewed simulated-data results,
not production specifications, and are not recalculated during Phase 4 fit.

Phase 4 asks whether nonlinear unsupervised methods can achieve a better
balance of detection, coverage, latency and alarm burden than these fixed
benchmarks. The known Phase 3 test outcomes inform the research question;
they do not enter Phase 4 fitting, scaler fitting or threshold calibration.
Because those outcomes have already been inspected, this is a **comparative
benchmark**, not a fresh independent or blind holdout. Use fresh simulated
batches/disturbance scenarios for final confirmatory validation. The code
does not implement generation of those additional batches.

## 2. Model grid

| Detector | Raw online | Native standardized residual | Common standardized residual | Completed batch |
|---|---|---|---|---|
| Isolation Forest | A/B | A/B | A/B | A/B |
| One-Class SVM (RBF) | A/B | A/B | A/B | A/B |
| Dense autoencoder | A/B | A/B | A/B | — |
| LSTM autoencoder (optional) | — | A/B | A/B | — |

22 default fits (18 online + 4 retrospective); 26 with optional LSTM.
The exact fitted Phase 3 PCA feature lists are reused: 20 raw features;
13/15 native residuals, A/B; 13 common residuals; 11 retrospective variables
in the reviewed dataset. These counts are not hardcoded. Phase 3 feature
whitelists exclude labels, identifiers, time, controller flags and simulation
outcomes from predictors. The finite complete-case training data is checked.
No label-based training or supervised classifier is used.

- Isolation Forest: 200 trees, maximum 256 observations per tree, higher
  anomaly score = negative sklearn score_samples. Contamination setting
  is not used to create alerts.
- One-Class SVM: RBF kernel, nu 0.05, gamma scale. The score is
  1 - score_samples / sum(dual_coef); it is a monotone complement of
  weighted RBF support similarity, not a probability or fault prevalence.
  Cap training at 4,000 online observations to limit kernel scaling.
- Dense autoencoder: sklearn MLPRegressor, 32–6–32 hidden layers (bottleneck
  capped at n_features-1), ReLU hidden, linear output, Adam, 60 epochs,
  MSE reconstruction. A fixed epoch budget avoids row-random internal
  validation or using calibration batches for early stopping. Train on
  standardized input to reconstruct itself. The defining anomaly score is
  mean squared standardized reconstruction error. The sklearn optimization
  objective (training loss) also includes regularization and is not
  numerically the same as the reported anomaly score.
- Optional LSTM autoencoder: TensorFlow/Keras encoder, RepeatVector,
  LSTM decoder and time-distributed linear output. 10 consecutive samples
  ending at the current timestamp, 8 hidden units capped at n_features-1, 15
  epochs, whole-window reconstruction loss. Score **only the last timestep**
  MSE to produce a causal current-timestamp anomaly score. Window starts,
  gaps, missing variables and unsupported reference rows are unscorable.
  No future rows, no across-batch windows, no interpolation. Ten samples
  give 2 h sampled coverage (1.8 h elapsed span); the first nine ticks
  of each uninterrupted block are warm-up. This optional backend was not
  executable in the build environment, so run the local optional test
  before using the LSTM grid.
- Retrospective IF and SVM: fit to all eligible normal training batches
  (20/60 expected), with one row per completed batch. No dense/LSTM model
  is fitted to such a small independent population.

For online models, standardize on *all complete normal training rows*
using training mean and population SD. Deterministic seeded subsampling
balances fitting examples across batches with unused quota redistribution;
IF/AE/LSTM cap at 12,000 examples, SVM at 4,000. The caps avoid quadratic
SVM memory and unbalanced long-batch influence, but reduce information
available to the estimator. Normal training examples remain autocorrelated;
row counts are not independent sample counts. All eligible validation
and benchmark observations are scored, with no scoring subsample.
Model hyperparameters are initial prespecified research choices, chosen
without optimizing against faults. Runtime environment versions recorded.

## 3. Alarm policy and interpretation

Reuse the exact Phase 3 policy, verified against the Phase 3 manifest.
Empirical validation quantile grid, lowest candidate meeting both budgets:
1 new episode per 100 eligible hours and 1% persistently alerted rows.
Three consecutive eligible exceedances required before online alarm,
strict exceedance, reset on missing/unsupported rows, gaps, non-exceedance
or new batch. First alarm is never backdated. A completed-batch detector
uses one score with no persistence and <=20% of eligible normal validation
batches flagged. Quantile 1.0 is the conservative fallback. A high quantile
or a flat score distribution is a diagnostic concern, not proof of normal
operation. Thresholds may vary between algorithms; do not compare score
magnitudes. Validation budgets are research settings and not validated
industrial limits; calibration performance does not establish future
false alarm rates or fault sensitivity.

Autoencoder per-feature contributions are squared standardized reconstruction
errors divided by feature count (sum = MSE), exported at persistent episode
onsets using Phase 3's contribution report. IF and SVM have no exact additive
variable decomposition, so contribution CSVs for them are intentionally
empty. Feature importance/perturbation explainability belongs to Phase 5.
No model contributions establish a physiological root cause.

## 4. Install and execute (Windows Anaconda Prompt)

Extract ZIP into a temporary folder and merge its folders into the existing
repository root, not into a new nested repository. All files are new.
Do not regenerate Phase 2 or Phase 3; the Phase 4 fit verifies the current
Phase 2 hashes against the Phase 3 manifest, Phase 3 model hashes, and
evaluation manifest linkage. Current Phase 3 frozen scores must exist.

```cmd
conda activate indpensim
cd /d "C:\Users\moone\OneDrive\Desktop\Root\DS_projects\Penicillin batch fermentation\industrial-fermentation-anomaly-detection"
python -m pip install -r requirements-phase4.txt
python -m unittest discover -s tests -p "test_phase4*.py" -v
```

Default expected: seven passing tests and one optional TensorFlow test
skipped if TensorFlow is not installed. The integration test uses synthetic
normal/fault signals and builds small temporary Phase 2/3/4 artifacts.

### Choose default or optional temporal grid *before* fitting

Default (recommended first): use config/ml_monitoring.yaml. Full pipeline
uses CPU on local machine. No TensorFlow needed. There are 22 fits.

Optional temporal grid: config/ml_monitoring_lstm.yaml adds four LSTM fits.
Use a compatible Python environment with TensorFlow CPU installed. On
Windows, consider cloning the environment rather than altering the one
used for Phase 3. Test the optional backend locally. If dependency
installation is incompatible with the environment, use default grid.
The two configurations use the same output directory—choose one and
do not mix fit/evaluate configs.

```cmd
python -m pip install -r requirements-phase4-lstm.txt
python -m unittest discover -s tests -p "test_phase4*.py" -v
```

### Fit and calibrate on development data only

Default:

```cmd
python -m src.ml_monitoring.pipeline fit
```

Optional alternative:

```cmd
python -m src.ml_monitoring.pipeline fit --config config/ml_monitoring_lstm.yaml
```

No Phase 4 held-out score files are created. Model metadata JSON records
features, training batches, scaler parameters, sample quotas, network loss,
calibration batches and threshold. Serialized joblib or Keras payloads are
hashed. Only load trusted locally-generated model artifacts; joblib files
can execute code during deserialization. Fit records hashes of code and
required Phase 2 / reviewed Phase 3 artifacts. Evaluation checks hashes
and fitted runtime versions before loading the estimators.

```cmd
jupyter lab
```

Run notebooks 12–14 for A and B. Inspect calibration feasibility, coverage,
component/feature contract, training examples, AE loss, normal alert time
and flagged-batch fraction. Check if quantile 1.0 is chosen or extreme
scores dominate. Keep the selected parameters fixed before evaluate.
If correcting an actual implementation/configuration issue before benchmark
evaluation, use fit --overwrite (same --config argument if optional);
the command refuses overwrite after Phase 4 evaluation exists.

### Frozen benchmark evaluation

Once development is reviewed, choose a single evaluation invocation.
Recommended default with provisional fault events:

```cmd
python -m src.ml_monitoring.pipeline evaluate --provisional-events
```

Optional temporal grid:

```cmd
python -m src.ml_monitoring.pipeline evaluate --config config/ml_monitoring_lstm.yaml --provisional-events
```

Omit --provisional-events only if not studying fault windows; do not run
both commands on the same output. Existing evaluation cannot be overwritten.
Open notebook 15 after the benchmark is generated.

## 5. Outputs

All Phase 4 outputs are under data/models/phase4/:

- manifest.json: full frozen configuration, model hashes, dependency versions,
  code and prerequisite fingerprints.
- development_summary.csv: one record per model with calibration metrics.
- A/ or B/algorithm__feature_set/: model.json, estimator.joblib (or .keras),
  calibration_grid.csv, scores.parquet, split_metrics.csv, batch_metrics.csv,
  contributions.csv. Fitting output contains train and validation only.
- evaluation/manifest.json: frozen model linkage, provisional-event flag.
- evaluation/test_summary.csv: Phase 4 only, per split and operating group.
- evaluation/benchmark_summary.csv: both Phase 3 and Phase 4 model aggregates;
  includes normal alarm burden, fault-batch flagged fraction, coverage and
  optional provisional event overlap/new-episode/latency.
- evaluation/paired_pca_metrics.csv: each ML model compared with corresponding
  raw/native/common/batch Phase 3 PCA on jointly scorable rows and shared
  batches, per split/operating group. Original alert states and episode starts
  retained, not recalibrated or restarted after restricting support.
- evaluation/paired_pca_event_metrics.csv (provisional flag): event-level
  comparison under same shared support. Full batch grid retained; both
  models' original alarms masked to common eligible times. Some windows can
  be partially/unscorable; report all/scorable counts and new onsets.
- evaluation/matched_common_metrics.csv: A/B common-variable comparison
  within each ML algorithm on mutually held-out rows and joint coverage.
- evaluation/A or B/model/: scores, split/batch metrics, AE contributions,
  optional provisional event table, event summary and point metrics.

Phase 3 aggregate and ML comparisons in benchmark_summary.csv use model's
own coverage; paired reports are essential for fair comparisons, especially
LSTM warmup. For A, normal aggregate includes cross-strategy test; B uses
normal test across three groups. Compare A/B on matched common-variable
report, not raw aggregated false alarm rates for different populations.
Episode counts and alerted-row fractions capture distinct operating burden.
Already-active alarms do not constitute new event detection. An alert
after a provisional window may reflect post-disturbance recovery.

## 6. Next review and GitHub

Share development_summary.csv and Phase 4 manifest (plus 12–14 notebooks)
before evaluation. After evaluation share benchmark_summary.csv,
paired_pca_metrics.csv, paired_pca_event_metrics.csv, matched_common_metrics.csv,
test_summary.csv and notebook 15. For fault-specific questions include the
individual provisional_fault_events.csv files. No large Parquet uploads
needed unless troubleshooting.

Retain Phase 3 as fixed statistical reference and do not tune Phase 4
hyperparameters against these benchmark metrics. Compare detection vs false
alarms vs latency and coverage; do not choose based only on accuracy.
Small independent sample counts and repeated windows per batch limit
inference. This is not validated release or plant control software.
For a final independent benchmark use new simulated batches; Phase 5 will
consider explanation, alarm fusion, further domain features and confirmation.
Exclude generated data/models from Git (including joblib and Keras models);
commit source, configuration, docs, tests and selected notebooks/reports.
