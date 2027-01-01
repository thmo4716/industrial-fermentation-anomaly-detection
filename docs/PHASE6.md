# Phase 6 — Frozen inference, replay and research application

## Architecture and scope

The reviewed Experiment B Phase 5 research recommendation is raw_dense.
The fixed channels are:

| Channel | Frozen source | Role |
|---|---|---|
| Primary | Phase 4 raw dense autoencoder | Sensitive online detector; original threshold and persistence |
| Confirmation | Phase 5 vote_and | Three distinct frozen core model alerts; same persistence, critical latch and clear logic |
| Recipe | Phase 3 recipe | Separate conformance diagnostic, not a vote |
| Retrospective | Phase 3 batch_pca | Completed-batch assessment only |

The core is common-residual PCA, common-residual dense AE, native-residual
One-Class SVM. AND confirmation is separate from the primary detector: it
does not suppress primary warnings, and its own critical state does not imply
that raw dense AE is concurrently active. No new OR fusion is calibrated,
and the historical pairwise event union is not described as an implemented
policy's sensitivity.

Only approved online sensor columns are used. Raw telemetry is transformed
against the frozen Phase 2 elapsed-tick reference; unsupported reference ticks
or missing required values result in unavailable detector scores rather than
imputation. The primary raw detector can remain eligible without supported
residuals. The frozen model's own center/scale is applied exactly once by
existing Phase 3/4 scoring functions. Score pointwise, then apply causal
persistence, with reset at missing support, discontinuous tick or batch boundary.
The code works on complete batches or observed prefixes. It is a research
batch-inference and replay workflow, not a connected real-time streaming service.
The dashboard is read-only and exposes saved predictions progressively.

Explainability: same-time PCA T²/SPE and dense reconstruction components,
SVM local training-center replacement score drops at confirmation transitions,
physical golden batch deviations (value, median, scale and z). Components
are ranked by absolute magnitude, with sign preserved; they are not root-cause
proof. No fault labels are passed to online inference. Batch PCA reuses the
existing domain totals and batch feature builder on explicitly completed,
fully observed contiguous telemetry only. If a batch is incomplete, gapped,
or missing a sensor, retrospective assessment is unavailable. This is a
conservative new completeness rule for future data.

## 1. Install the extension

Extract the ZIP directly into the existing repository, merging directories.
No earlier Phase 1–5 code or artifact is overwritten. Run from the repository
root in Anaconda Prompt. Preserve your corrected Phase 5 policy.py; the
correction is part of the frozen manifest. No packages need to be added to
the scoring environment.

    conda activate indpensim
    python -m unittest discover -s tests -p "test_phase6*.py" -v
    python -m src.deployment.pipeline register

Register verifies Phase 2–5 manifests, predecessor/model checksums, the
completed Phase 5 report and its hashes, corrected Phase 5 code, runtime,
chosen detector architecture and original fit versions. It creates
data/models/phase6/profile.json. This is a research profile registered before
new independent data are scored, not a validated deployment. Do not modify
the profile/config or re-register after seeing independent outcomes. The
Phase 6 code and Phase 2 inference helper hashes are recorded. Original
joblib models are trusted local artifacts only; never supply untrusted ones.

## 2. Replay a reviewed historical batch

    python -m src.deployment.pipeline replay --batch 91 --run-id replay-91
    python -m src.deployment.pipeline replay --batch 26 --run-id replay-26

Batch 91 is a known fault-designated batch, and 26 is a held-out normal
recipe batch in Experiment B. Replay reads the original Phase 2 raw sensor
values rather than copying Phase 5 predictions. It recomputes primary, core,
recipe, confirmation, and batch PCA scores and checks parity against each
original frozen evaluation. Any mismatch aborts, leaving no completed run.
The replay manifest is explicitly labelled reviewed_replay. This is not an
independent test. Simulator labels are exported separately for optional
retrospective inspection only.

For sequential console replay (e.g., five simulated hours per real second):

    python -m src.deployment.pipeline simulate --run-id replay-91 --batch 91 --speed 5 --max-steps 150

Speed 0 prints immediately, max-steps 0 prints all. Saved scores are pointwise
and causal; the console/UI reveal only the prefix. These scripts do not
connect to live instruments or issue control commands.

## 3. Launch Streamlit (separate environment)

Streamlit is intentionally a different environment, so installing the app
does not change the frozen scoring NumPy/pandas/scikit-learn/joblib versions.

    conda create -n indpensim-dashboard python=3.11 -y
    conda activate indpensim-dashboard
    python -m pip install -r requirements-phase6-dashboard.txt
    python -m streamlit run app/fermentation_monitor.py

Choose replay-91 or replay-26 and the batch; use the position slider and
step buttons to reveal the next observations. The app provides:

- Primary raw AE score/threshold and alert, three component score ratios,
  independent AND confirmation severity, and recipe conformance.
- Golden batch reference trajectory (median and historical 5–95% envelope).
- Transition-specific diagnostic plots and raw/reference values.
- Alarm transition history restricted to the selected replay position.
- Retrospective batch PCA revealed only at the last observation when the
  input was explicitly complete.
- Optional historical fault labels up to the revealed position, and separate
  independent-labelled-cohort report if one has been computed.

The dashboard reads saved CSV/Parquet artifacts, checks profile and prediction
file hashes, and never loads joblib/estimator models. Return to indpensim
for all inference, replay, and validation commands:

    conda activate indpensim

## 4. Independent simulation workflow (new data required)

The available 100 original runs and all their prior benchmark outcomes have
already been reviewed. Do NOT use them, rename their IDs, split them again,
or tune on them to claim independent validation. Generate genuinely new
IndPenSim runs (fresh random seeds, source runs, and predeclared operating
strategies/fault scenarios). Retain source export files and simulator seed/run
metadata. Do not inspect their labelled errors or adapt the profile to them
before frozen predictions are saved. Independent simulation is a research
confirmation exercise, not evidence of production performance.

The proposed fixed research cohort requires at least 15 new normal batches
(at least 5 each recipe, operator, PAT control) and 10 new faulty batches.
Prefer more batches and randomized predefined fault conditions if available.
If the simulator cannot produce this cohort, perform exploratory inference
and report validation as inconclusive. Fault window semantics remain
provisional and must correspond to the simulator's fault-active indicator.
The code does not install or generate IndPenSim simulation data.

### A. Prepare separate telemetry and truth

The standard input schema is in examples/telemetry_template.csv (header only).
The frozen original online-column list is authoritative. Batch ID must be a
new positive integer, time_hr is elapsed hours starting at 0.2 h, tick is
optional and must equal time_hr / 0.2. All required sensor columns must be
present; blank sensor values stay unavailable. No fault labels, batch strategy,
or other metadata are allowed in infer telemetry. Do not normalize the values
or change units yourself. Standard single/multiple-run CSV or Parquet with
canonical names or source labels in config/feature_config.yaml can be prepared
as follows (replace file names with actual exports):

    python -m src.deployment.pipeline prepare --input data/new_exports/batch101.csv --batch-id 101 --output data/independent/telemetry_101.csv --truth-output data/independent/labels_101.csv

The optional truth output extracts simulator fault columns if both are
available. Keep the labels separate and ideally have another person retain
them until prediction is complete; this command merely separates files, not
proof of blinding. For complex/irregular original simulator headers, first
export a conventional rectangular CSV using the earlier Phase 1 reader or
data source; do not pass broken headers to prepare. Do not use the Phase 1/2
train/test-building commands on new runs. If exporting one run at a time,
assign a new global batch ID with --batch-id (only single-source batch allowed).
Use header-only examples/truth_template.csv if labels must be prepared manually:
one row per tick, binary fault_batch constant per batch, binary fault_active
at each timestep; all faulty runs need at least one active window.

Repeat for each run. Combine prepared telemetry and labels separately using
the quoted glob patterns (Windows Anaconda Prompt):

    python -m src.deployment.pipeline combine --kind telemetry --inputs "data/independent/telemetry_*.csv" --output data/independent/telemetry.csv
    python -m src.deployment.pipeline combine --kind truth --inputs "data/independent/labels_*.csv" --output data/independent/truth.csv

The independent cohort requires full contiguous time grids from tick 1.
If a measurement is missing, retain its row with NaN and keep its truth label.
Do not invent missing ticks or interpolate. A gapped input can be used in
unverified online inference, but not the independent workflow.

### B. Document provenance and freeze predictions

Copy examples/independent_provenance_template.csv to
data/independent/provenance.csv and fill one row per new batch:

- batch: same numeric ID as telemetry, disjoint from all historical runs.
- simulation_run_id: unique ID from the actual simulation (or your recorded ID).
- seed: actual fresh, unique seed for each newly generated run.
- operating_strategy: recipe, operator, or pat.
- source_export: path to the actual retained export file, relative to repository
  root or absolute. Its bytes are hashed and recorded; no label values parsed.
- independence_attested: true ONLY if genuinely new independent runs with an
  uninspected evaluation cohort.

Then:

    python -m src.deployment.pipeline infer --input data/independent/telemetry.csv --provenance data/independent/provenance.csv --complete --run-id independent-01

This verifies distinct IDs, per-run seed/run provenance, hashes source exports
and telemetry, and checks for duplicate historical/incoming trajectories
(including obvious truncated historical prefixes). These are guardrails,
not mathematical proof of simulation independence: they cannot detect all
transformed/relabelled copies, verify a simulator seed, or establish blinding.
The complete flag is your explicit attestation all runs ended. The code does
not infer completion from the fault label or final time. No labels are read
by inference. The prediction manifest and all output bytes are hashed. An
infer command without provenance is labelled unverified_inference; even a
complete such prediction cannot be used by the independent validation CLI.

### C. Reveal truth and evaluate once

Only after predictions are locked:

    python -m src.deployment.pipeline validate --run-id independent-01 --truth data/independent/truth.csv

Validation refuses replay and unverified prediction runs, validates exact
label/time alignment, verifies frozen outputs, and writes a separate
validation directory. No model is re-fit. It reports own and shared primary/
confirmation support, provisional fault windows (overlap, new episode,
already-active, latency), normal alert episode frequency, alerted rows,
operating-strategy metrics, completed-batch flags, and descriptive 95%
percentile bootstrap intervals resampling whole batches rather than treating
correlated time points/windows as independent. The separate recipe diagnostic
is reported, not part of the joint primary/confirmation decision.

The preregistered research gates in config/deployment.yaml retain the original
1 episode / 100 eligible hours, ≤1% alerted normal rows, ≥90% coverage for
normal/fault, and add a conservative per-strategy normal budget requirement,
minimum cohort counts, 80% primary and 50% confirmation new-window rate, and
90% retrospective fault batch detection with ≤20% normal batches flagged.
These are design choices proposed for research, NOT scientifically established
plant specifications. The raw dense operator subgroup already exceeded 1%
on the prior benchmark; independent per-strategy performance can fail.
Small cohorts or failed gates must be reported honestly; do not tune against
this cohort. A new design would require another genuinely new assessment
population. A result that passes is not GMP validation or autonomous control
authorization. No combined OR-channel policy is scored here.

## 5. Outputs and verification

Phase 6 uses a new data/models/phase6 tree and never overwrites a completed
profile, prediction run or validation result. A failed run cleans its staging
directory; do not delete successful artifacts to bypass the guard. Run IDs
identify immutable predictions. Use a new run ID only for genuinely new
inputs or a separate replay demonstration.

Prediction run: manifest.json, telemetry.parquet, online_scores.parquet,
reference_profile.parquet, feature_contributions.csv, reference_diagnostics.csv,
retrospective.csv, retrospective_contributions.csv. Replays include
replay_parity.csv and reviewed_truth.csv; independent runs include provenance.csv.
Validation: manifest.json, acceptance_summary.json, acceptance_report.csv,
benchmark_summary.csv, group_metrics.csv, event_metrics.csv,
cluster_bootstrap_ci.csv, retrospective_summary.csv.

Use notebook 20 (optional) to review replay parity or independent validation
outputs. Upload replay_parity.csv, the prediction manifest, and independent
validation CSV/JSON plus notebook 20 for review. Do not upload large prediction
Parquet files unless debugging.

## 6. GitHub publication

docs/PORTFOLIO_README.md is a ready-to-adapt project landing page. Review
against your local results before replacing the existing README.md. Commit
source/config/tests/notebooks/docs/app and carefully reviewed aggregate metrics
and screenshots. Keep data, model files, simulator run provenance, logs and
large generated artifacts out of the public repository; use the suggested
ignore rules in docs/GITHUB_PUBLICATION.md and verify the underlying dataset's
license and any third-party simulator terms before redistributing data.
Clearly mark the research benchmark and independent validation status.
