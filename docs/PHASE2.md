# Phase 2 — Feature engineering and batch partitioning

This is a drop-in extension for the existing local
`industrial-fermentation-anomaly-detection` repository. It does not replace
Phase 1 scripts, notebooks, `project_config.yaml`, or data. It reads the existing
Parquet parts (113,935 observations, 37 columns, 100 batch IDs). It does not
read or change the 2.5 GB source file.

## Run on Windows

1. Extract this ZIP to a temporary folder. Copy the contents of its
   `config`, `src`, `notebooks`, `tests` and `docs` directories into the same
   directories in the local repository. Merge folders; do not replace entire
   folders. No existing Phase 1 filenames should be replaced. If a Phase 2
   filename already exists, compare it before replacing.
2. In Anaconda Prompt, activate your existing environment and go to the
   repository root (adjust path if needed):

   ```cmd
   conda activate indpensim
   cd /d "C:\Users\moone\OneDrive\Desktop\Root\DS_projects\Penicillin batch fermentation\industrial-fermentation-anomaly-detection"
   dir config
   dir data\processed\process_parquet
   ```
3. Check dependencies (already present if Phase 1 ran):

   ```cmd
   python -c "import pandas,numpy,pyarrow,yaml,matplotlib; print('Dependencies OK')"
   ```

   If missing, use `python -m pip install -r requirements.txt`. No new
   production dependency beyond Phase 1. Tests use Python's built-in unittest.
4. Run the Phase 2 tests **before** processing the real data:

   ```cmd
   python -m unittest discover -s tests -p "test_phase2*.py" -v
   ```

   Or run the entire repository's existing pytest suite with
   `python -m pytest tests -v` (if pytest is installed).
5. Check the partitions:

   ```cmd
   python -m src.data.split_batches
   ```

   Result: `reports/inspection/phase2_batch_splits.csv`. Review expected
   train/validation/test counts below. This command verifies every batch's
   control, PAT and fault designation against the known dataset.
6. Build features:

   ```cmd
   python -m src.features.build_features
   ```

   The first run creates `data/features/phase2`. To rebuild after deliberate
   configuration changes, run `python -m src.features.build_features --overwrite`.
   The script stages outputs before replacing a previously completed Phase 2
   directory. It rejects unrecognized existing directories. It never deletes
   the Phase 1 Parquet parts. Allow several GB of free space (working memory
   and storage depend on rolling windows and Parquet compression).
   If the source schema, grid or completeness checks fail, stop and review
   the error. Do not bypass the guards.

7. Open JupyterLab:

   ```cmd
   jupyter lab
   ```

   Select your indpensim kernel; run notebooks 03–06 in order. Each notebook
   finds the repo root whether launched from root or notebooks/. They load
   the already-generated features; they do not fit models or overwrite
   data. Notebook plots are intentionally restricted to training/validation
   batches, not held-out fault/test signals.

## Frozen batch assignments

| Experiment | Training | Validation | Normal test | Cross-strategy normal test | Fault test |
|---|---|---|---|---|---|
| A | 1–20 (20) | 21–25 (5) | 26–30 (5) | 31–90 (60) | 91–100 (10) |
| B | 1–20, 31–50, 61–80 (60) | 21–25, 51–55, 81–85 (15) | 26–30, 56–60, 86–90 (15) | — | 91–100 (10) |

A uses a recipe-driven reference, B pools the three normal operating
strategies. B is not a set of strategy-specific references. Both are frozen
experiments; keep test data untouched until Phase 3+ evaluation, and avoid
selecting models based on comparative test results. If more formal model
selection is desired, perform grouped validation *within* training
batches, refitting all transforms in each fold.

## Generated data contract

All online tables share keys `batch,time_hr,tick` (integer tick = time / 0.2).
Join only by keys, or enforce one-to-one alignment; never assume arbitrary
row order. The batch tables use `batch` as key. Columns use stable aliases
mapped in config/feature_config.yaml. Files:

```text
data/features/phase2/
  manifest.json
  metadata.parquet                # identifiers, fault labels, group and split
  batch_splits.csv                 # one row per batch
  batch_context.parquet            # retrospective final/last observed states and times
  online/
    raw.parquet                    # A: 20 candidate online measurements
    temporal.parquet               # C: causal lags/rates/rolling statistics
    domain.parquet                 # D: cumulative/process-control features
  A/ and B/                        # experiment-specific
    reference.parquet              # tick, training coverage, per-variable statistics
    residual.parquet               # B: residual, z and outside-envelope indicator
    batch_features.parquet         # retrospective features, one row per batch
    batch_reference_coverage.parquet
    reference_coverage_by_split.csv
    scalers.json                   # train-only feature means, SDs, exclusions
    raw_training_audit.csv
    temporal_training_audit.csv
    domain_training_audit.csv
    residual_training_audit.csv
    batch_training_audit.csv
```

The letters A–D in comments denote **feature families**, not experiment IDs.
The raw/temporal/domain blocks are shared because their transforms are
within-batch causal, but each experiment has an independent train-only
scaler and reference. Stored tables are unscaled for interpretability.
Phase 3 uses `scalers.json` and `transform_scaler` to transform the
chosen block; only parameter names are model features. A conservative
initial baseline is raw, followed by residual, then add temporal and domain
blocks. Do not concatenate all table columns indiscriminately.
Example (from root, after build):

```python
import json
import pandas as pd
from src.features.preprocessing import transform_scaler
from pathlib import Path
base = Path("data/features/phase2")
raw = pd.read_parquet(base / "online/raw.parquet")
meta = pd.read_parquet(base / "metadata.parquet")
sc = json.loads((base / "A/scalers.json").read_text())["raw"]
joined = raw.merge(meta[["batch","tick","split_A"]], on=["batch","tick"],
                   validate="one_to_one")
train = joined.loc[joined.split_A.eq("train")]
X_train = transform_scaler(train, sc)
```

## Methodology and limitations

- 20 initial online candidates: 11 manipulated variables and 9 possible
  process responses. Two globally constant channels (agitator and ammonia
  shots) remain in Phase 1, not the baseline. Offline measurements
  (98.19% unobserved) and three simulator states are kept separate; do not
  impute them indiscriminately. The raw input audit rejects unexpected
  missing/nonfinite online values.
- Fit mean/SD standardizers and constant-feature exclusions **only**
  on the training split. They are observation-weighted (longer batches have
  more rows). Raw values are never transformed using test statistics.
- Golden reference uses actual elapsed time on the validated 12-minute
  grid, not percent of completed duration. At each tick, calculate median,
  5th/95th empirical quantiles, SD and number of distinct historical
  training batches. The quantiles are descriptive reference envelopes,
  not validated control limits. Require at least five training batches,
  and no extrapolation to unsupported late time points. Unsupported
  residuals are NaN, not zero or normal. Standardized residuals use SD
  with a floor of max(1% global training SD, 1e-8); this is a pragmatic
  starting regularizer and must be validated, particularly for deterministic
  feed schedules. The in-sample training residual distribution is
  optimistic because its reference includes those batches; compare with
  held-out validation, or use leave-one-batch-out fitting in later work.
- Lag 1 and 5 samples (12 min, 1 h), one-step rates, trailing full windows
  of 1, 4 and 8 h (5,20,40 observations). Each includes the current observation;
  rolling window warmup is deliberately missing, never backfilled.
  Other lengths (2 h, 24 h) are configurable. Future data and measurements
  from another batch never enter a feature. Preserve NaNs until a Phase 3
  complete-case/common-coverage policy; report coverage beside metrics.
- Domain totals approximate cumulative liters under a right-endpoint
  rectangular grid convention (source labels and measurement availability
  remain provisional). Acid/base and heating/cooling combined rates
  represent total control activity, not net chemical or thermal flux.
  RQ, volume-normalized rates and weight/volume are off by default pending
  unit/quantity verification. Enable in YAML only after validating units.
  Vessel weight/volume may include tare; not assumed to be broth density.
- Batch features summarize completed runs; duration, last, and aggregate
  values are *never* online predictors. Batch residual summary coverage
  is separate; outcome context is kept out of predictors. Last offline
  sample is not necessarily terminal or known online. Yield statistics
  from the separate source CSV are not integrated yet because its units
  remain unresolved.
- Fault flag is batch designation; fault reference has 21 contiguous
  positive intervals, 1,256 samples. Semantics are still provisional.
  No labels or identifier values enter feature matrices. Do not fit on
  91–100. Active-window detection is not the same as detection of
  lingering post-disturbance effects. Evaluate false alarm burden and
  event latency in Phase 3+ after confirming fault definitions.
- Simulation benchmark only; no real plant validation or production alarm
  thresholds. No fault type is inferred from interval timing.

## GitHub checkpoint

Do not commit local data or generated feature Parquet files; the original
Phase 1 .gitignore already excludes data/features contents. Check it with
`git status --short` and `git check-ignore data/features/phase2/manifest.json`.
Commit configuration, code, tests and notebooks (review outputs for size).
Add selected **training/validation** figures and a short Phase 2 summary to
the repository README only after executing successfully.
No source data or personal paths are embedded in the notebooks.

## Share for review

After your local run, send the four saved notebooks (outputs intact),
`manifest.json`, `batch_splits.csv`, both
`reference_coverage_by_split.csv` files (rename A/B copies for upload if
needed), and the two experiment training audit CSVs for raw/residual.
No large Parquet files are necessary. Phase 3 will develop univariate
reference rules and PCA T²/SPE; no anomaly thresholds or performance
metrics are fitted here.
