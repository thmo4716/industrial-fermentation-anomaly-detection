# Industrial Fermentation Anomaly Detection

An end-to-end industrial bioprocess monitoring research project using the simulated
IndPenSim penicillin fermentation dataset. Designed to connect fermentation
science, manufacturing quality, statistical process monitoring and machine learning.

## Project objective

Detect process deviations during fermentation, distinguish legitimate operating
strategy variability from abnormal observations, explain model alerts using
process variables, and separately assess completed batches.

## Monitoring architecture

    Sensor telemetry (20 online candidate variables)
         |
         +-- Raw dense autoencoder ------ primary anomaly detection
         |
         +-- Frozen golden batch reference
                |-- PCA
                |-- Dense residual autoencoder  --> AND confirmation channel
                |-- Native residual One-Class SVM
         |
         +-- Recipe conformance diagnostic
         |
         +-- Explicit batch completion --> retrospective batch PCA
         |
         +-- Causal replay, diagnostics, Streamlit research dashboard

The system uses batch-level split assignment, frozen training-only reference
profiles and model fitting, validation-only alarm calibration, causal scoring,
threshold persistence, severity escalation, and missing-support handling. The
two primary/confirmation channels are independent outputs, not an untested OR
policy. PCA and reconstruction contributions plus SVM local sensitivity and
golden batch context enable process-informed investigation.

## Selected quantitative findings — historical simulated research benchmark

Experiment B (19 online model/ensemble candidates in Phase 5 selection; 15 normal
benchmark batches, 10 fault-designated batches, 21 provisional fault windows):

| Channel | Fault windows with new alarm | Normal episodes / 100 h | Alerted normal rows |
|---|---:|---:|---:|
| Raw dense AE | 18/21 | 0.491 | 0.468% |
| Common residual dense AE | 16/21 | 0.263 | 0.222% |
| Common residual PCA | 13/21 | 0.643 | 0.327% |
| Native residual SVM | 17/21 | 0.701 | 0.573% |
| AND voting | 13/21 | 0.088 | 0.076% |

- Raw dense autoencoder led the qualified candidate ranking; median observed
  latency among detected windows was 24 minutes with 100% score coverage.
- AND voting reduced normal alarm episode frequency by ~86% relative to
  common-residual PCA and detected the same 13 provisional windows with new
  alarms. It flagged 2 of 15 nominally normal batches.
- The raw dense detector and AND confirmation had complementary historical
  new-onset coverage: 18 and 13 windows, respectively, 10 jointly detected and
  21 distinct across the pair. This retrospective union does **not** establish
  performance of a combined calibrated policy.
- Retrospective PCA flagged 10/10 fault-designated batches and 2/15 normal
  batches in Experiment B.
- Training on broader operating strategies improved monitoring behavior versus
  a restricted operating population. Comparisons of unequal normal populations
  are interpreted cautiously; matched analyses are preferred.

The benchmark is exploratory: earlier results informed model selection; there
is no blind held-out claim. Independent simulated cohort validation is pending
until new data are generated and evaluated. These metrics are not evidence of
manufacturing or regulatory approval.

## Repository map

- config/: explicitly documented feature, split, statistical, ML, ensemble and
  research deployment configurations.
- src/: reproducible ingestion, feature engineering, models, evaluation,
  ensemble policies and frozen inference.
- notebooks/: numbered exploration, characterization, development, evaluation
  and deployment notebooks.
- tests/: automated unit tests, anti-leakage and behavior checks.
- app/: read-only Streamlit research dashboard.
- docs/: phase-specific execution and interpretation guides.

## Getting started

Use the Phase 1–5 instructions to build the frozen artifact chain from an
authorized copy of IndPenSim. Raw input and generated artifacts are not shipped
with this repository. Use the exact scoring environment versions recorded in
the fitted manifests. See docs/PHASE6.md for the resulting inference workflow.

    python -m unittest discover -s tests -p "test_phase6*.py" -v
    python -m src.deployment.pipeline register
    python -m src.deployment.pipeline replay --batch 91 --run-id replay-91

Create a separate dashboard environment and install
requirements-phase6-dashboard.txt; run:

    python -m streamlit run app/fermentation_monitor.py

Dashboard screenshot: add a screenshot from your own local run after successful
verification. Do not represent a reviewed replay as independent performance.

## Skills demonstrated

Python, pandas, NumPy, scikit-learn, TensorFlow/Keras (optional earlier LSTM),
multivariate SPC, anomaly detection, golden batch modeling, causal persistence,
batch-level evaluation, score fusion, explainability, scientific interpretation,
reproducible artifact manifests, automated tests, Streamlit.

## Limitations and intended use

Simulated data, provisional fault labels, small number of independent faulty
batches, repeated fault windows within batches, model selection bias from
previously reviewed benchmark. The prototype is for research and portfolio
demonstration; no plant-control or batch-release functionality. See the source
dataset/simulator terms before distributing datasets, models, or exports.
