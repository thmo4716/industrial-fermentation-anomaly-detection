# System model card — frozen research monitoring profile

| Field | Description |
|---|---|
| ID/version | IndPenSim monitoring / V1.0 documentation release; frozen Experiment B Phase 6 profile |
| Project maintainer | Thomas Mooney |
| Architecture | Raw dense AE, independent three-member AND confirmation, separate recipe diagnostic, retrospective batch PCA |
| Status | Research only; independent simulator evaluation complete, full model research gates not met |
| Input | 20 canonical online process sensor/manipulated variables at 0.2 h; batch/time keys excluded as model features |
| Outputs | Scores, eligible state, alarm timestamps/severity, transition contributions, completed-batch PCA flag |
| Runtime | Python 3.11.18; NumPy 2.4.6; pandas 3.1.2; sklearn 1.9.1; joblib 1.6.0 (registered version strings) |
| Artifact access | Local immutable profile, fitted manifests and trusted binaries; not included in public package |

**Intended use:** illustrate anomaly detection, diagnostic triage and reproducibility on simulated batches in a research/educational portfolio. Users are data scientists and bioprocess subject-matter experts interpreting results. No automated batch release, plant actuation, safety-critical action, medical decision, regulatory qualification or deployment on real fermentation without a separately validated process. No probabilities of failure, contamination or product quality are inferred.

**Training and calibration:** 60 historical normal batches across recipe/operator/PAT, 15 normal calibration batches; 15 normal and 10 fault-designated historical benchmark batches (viewed during selection). Phase 2 reference, scalers and feature exclusions fitted on training only, thresholds/persistence from validation only. Simulator active labels reserved for evaluation. Model selection exploratory on historical outcomes. No refitting after registration for new evaluation.

**Testing:** two historical parity sequences 34/34 checks each; separate user-attested 25-batch cohort, 20 fault windows, 100% online coverage and 100% retrospective coverage. Raw AE 18/20 new events, 1.855 normal episodes/100h and 2.620% normal alert fraction; AND 15/20, 0.609, 0.609%. Both overall online gates fail, including strategy budgets. Batch PCA 9/10 faulty, 5/15 normal: gate fails. Median detection latency among detected events 0.4h for all three online outputs. See full [validation report](../INDEPENDENT_VALIDATION.md) for confidence intervals and subgroup findings.

**Operational robustness:** no missing support treated as normal; raw detector can remain eligible when reference models unavailable; gap/batch boundary resets; complete batch flag requires explicit completeness and full contiguous sensor coverage. State and thresholds freeze. Dashboard reveals only a prefix of saved causal predictions; not live streaming. Primary and confirmation outputs independent. No OR policy evaluated.

**Risks and limitations:** false alarms particularly under normal operator/PAT, missed substrate/base events, slow coolant detection, two batches per fault type, no new faulty operator/PAT runs, fixed duration, simulator-only domain, possibly shifted distributions (not proven), clustered events. Native flags locate imposed disturbances, not proven consequences. Explanations not causal.

**Governance:** new configuration or data population requires V2 designation, development and normal calibration separate from new test. Never tune against independent-01 and call it untouched; preserve original artifacts, complete campaign audit and hashes. User attested independence, not externally certified. No source rights guarantee; no raw data, models or third-party simulator distributed. Full audit console output not available to publication reviewer.
