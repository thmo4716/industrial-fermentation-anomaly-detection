# Reproducibility and local execution

## Two distinct workflows

**For the existing V1 repository:** do not rebuild features, refit models, change calibration or rerun registration. Retain the successful historical replay and independent predictions. View them, run tests and verify summaries. Earlier Phase documents describe development steps, not commands to rerun on the frozen run.

**For a fresh research reproduction:** obtain the authorized 100-batch IndPenSim input and stats file; configure the actual headers/paths using Phase 1 inspection, reproduce the batch splits and fit artifacts in a *separate clean checkout*, then reproduce the recorded configuration before any new independent analysis. Previously reviewed benchmark and independent cohorts remain viewed; simply re-executing does not establish another independent holdout. Exact equality can be environment-dependent, and public aggregate snapshots do not recreate model binaries.

## Environment

The registered scoring profile records Python 3.11.18, NumPy 2.4.6, pandas 3.1.2, scikit-learn 1.9.1, joblib 1.6.0. Phase 4 reviewed LSTM fit manifest also records TensorFlow 2.21.0. These are observed manifest strings, not a complete solver lockfile; availability/compatibility of those versions in a fresh machine was not tested here. Keep your existing `indpensim` environment and export its actual full spec privately:

```bat
conda activate indpensim
conda env export --no-builds > environment-local.yml
python -m pip freeze > requirements-local.txt
```

Review exports before publishing an environment lock (remove absolute paths, credentials and machine-specific prefixes). Do not alter the working scoring environment to install Streamlit. Use the Phase 4 requirements and optional LSTM requirements only for a new setup, alongside Phase 1 dependencies (numpy, pandas, pyarrow, PyYAML, matplotlib, Jupyter, scikit-learn, joblib, threadpoolctl). Platform/runtime changes can invalidate manifest checks; do not bypass them.

## Local verification of completed V1

From repository root in Anaconda Prompt:

```bat
conda activate indpensim
python -m unittest discover -s tests -p "test_phase2*.py" -v
python -m unittest discover -s tests -p "test_phase3*.py" -v
python -m unittest discover -s tests -p "test_phase4*.py" -v
python -m unittest discover -s tests -p "test_phase5*.py" -v
python -m unittest discover -s tests -p "test_phase6*.py" -v
python scripts/check_publication.py
```

Run any Phase 1 tests according to its actual README/scripts. Preserve the corrected Phase 5 policy.py from your local tests (writable copy for pandas/NumPy array mutation); do not restore an older ZIP or alter registered source. Tests may depend on optional installed packages. A public clone without model artifacts can verify the curated aggregate snapshots but not rerun parity/inference.

Original reported historical parity checks: 34/34 per replay table; 68/68 total across the two reviewed runs (normal 26 and faulty 91). Parity is implementation consistency, not independent detection performance. Publication check verifies the aggregate CSV/JSON snapshot values and hashes, not the model fit or original inference.

## View the dashboard

Existing completed local artifacts required.

```bat
conda create -n indpensim-dashboard python=3.11 -y
conda activate indpensim-dashboard
python -m pip install -r requirements-phase6-dashboard.txt
python -m streamlit run app/fermentation_monitor.py
```

If environment exists, activate instead of recreating. Select `replay-26`, `replay-91` or `independent-01`. Show normal and in-alert positions without selectively concealing misses. Batch PCA only at completed replay end; independent validation tab is a separate labeled evaluation. Use Notebook 20 with RUN_ID="independent-01" to read saved outputs. Optional console prefix replay from scoring environment: `python -m src.deployment.pipeline simulate --run-id replay-91 --batch 91 --speed 5 --max-steps 150`.

## Fresh development reference sequence (separate checkout only)

1. Read your preserved Phase 1 schema/ingestion README (e.g. docs/PHASE1_ORIGINAL.md, if retained), place authorized original dataset/statistics under configured paths, inspect and correct irregular headers; run validation/preparation and both EDA notebooks. Do not copy previously fixed config blindly if input versions differ.
2. Follow [Phase 2](../PHASE2.md):

       python -m src.data.split_batches
       python -m src.features.build_features

   Notebooks 03–06. Validate expected batches, train-only scalers and reference support.
3. Follow [Phase 3](../PHASE3.md):

       python -m src.monitoring.pipeline fit
       python -m src.monitoring.pipeline evaluate --provisional-events

   Notebooks 07–11. Historical event labels provisional.
4. Follow [Phase 4](../PHASE4.md). Reviewed run included the LSTM configuration; use exact fitted local configuration and dependencies:

       python -m src.ml_monitoring.pipeline fit --config config/ml_monitoring_lstm.yaml
       python -m src.ml_monitoring.pipeline evaluate --config config/ml_monitoring_lstm.yaml --provisional-events

   Notebooks 12–15. Base-only config will not reproduce the full comparison.
5. Follow [Phase 5](../PHASE5.md):

       python -m src.ensemble_monitoring.pipeline calibrate
       python -m src.ensemble_monitoring.pipeline evaluate

   Notebooks 16–19. Retain only feasible calibration policies. No overwrite of completed evaluations.
6. Follow [Phase 6](../PHASE6.md) **once, before looking at any new independent score outcomes**:

       python -m src.deployment.pipeline register
       python -m src.deployment.pipeline replay --batch 26 --run-id replay-26
       python -m src.deployment.pipeline replay --batch 91 --run-id replay-91

   Registration captures code, fitted artifacts and scoring runtime; replay aborts on discrepancy. Do not re-register the already-completed original V1.

## Independent MATLAB campaign and scoring

The earlier private extension `indpensim-matlab-independent-validation.zip` contains the working-copy preparation/audit helpers and exact campaign plan, but does not distribute proprietary/third-party simulator files. Keep it local until source code and license terms are reviewed. Obtain actual MATLAB IndPenSim source through the source's authorized distribution, preserve original unmodified copy, install working copy in a new directory, run synthetic helper tests and pilots, then the prespecified campaign. The helper patches explicit seed expression and two clock-seeded operator draws, not the underlying simulator fault schedules/equations. Distinct seed metadata does not establish system-level independence; reproducibility depends on solver, MATLAB runtime and remaining dependencies.

    Generate_Independent_Validation_Batches('validation')

From the separate helper directory (Windows, adapt path):

    python check_campaign.py --mode validation --folder "..\independent_working_v2\outputs_validation" --working "..\independent_working_v2"

Expected 25 batches, 28,750 rows, aligned source/combined labels. Preserve audit console output, actual run log, plan, working code and runtime manifest. Only if truthful, attest fresh runs with no selection based on predictions. For a fresh campaign, move output into `data/independent/matlab_campaign/` exactly as earlier helper README specifies, retaining source exports and split truth.

From local scoring repo, before viewing labeled outcomes; shown for original run ID, **do not rerun over an existing immutable result**:

```bat
python -m src.deployment.pipeline infer --input data/independent/matlab_campaign/telemetry.csv --provenance data/independent/matlab_campaign/provenance.csv --complete --run-id independent-01
python -m src.deployment.pipeline validate --run-id independent-01 --truth data/independent/matlab_campaign/truth.csv
```

The V1 reports were read from `data/models/phase6/runs/independent-01/validation/`. Preserve profile.json, prediction and validation manifest, telemetry and labels, source hashes, model artifacts and provenance in local storage. Do not distribute them automatically.

## Notebook and data publication constraints

Publish notebooks as source with sensitive outputs removed, especially tables of raw data, local paths, logs and full trajectories; rendered aggregate figures in publication docs provide evidence without bulky notebook outputs. A clean clone cannot reproduce exact scores without authorized source data and the original artifact chain. See [publication checklist](PUBLISH.md) and [result snapshot map](results/README.md).
