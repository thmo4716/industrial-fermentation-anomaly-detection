# Model comparison and selection

## Question and experimental design

Compare learning a recipe-only normal distribution (A: 20 recipe train, 5 normal recipe calibration, 5 recipe benchmark and 60 additional cross-strategy normal test batches) with a broader normal training population (B: 60 train, 15 calibration, 15 normal benchmark; each evenly split across recipe, operator and PAT). Both include ten historical fault-designated batches, excluded from fitting/calibration. Whole-batch splits prevent correlated rows from crossing partitions; A/B have different normal test populations, so use matched common support where possible.

Phases 3 and 4 evaluated univariate golden-batch signals, recipe conformance, PCA on raw and standardized residual features, common-variable residual PCA, retrospective batch PCA, Isolation Forest, One-Class SVM, dense reconstruction AE and LSTM exploration, with retrospective IF/SVM comparators. Reviewed Phase 4 run fit 26 models including LSTM. Models were fit to normal training data; limits were calibrated using normal validation and fixed research budgets. Fault labels were reserved for evaluation. A and B comparisons and Phase 5 selection were exploratory because the historical benchmark had already been viewed.

## Phase 5 selection evidence — Experiment B historical benchmark

Own-support estimates from the historical Phase 5 benchmark. New alarm events are used (not mere overlap), so native SVM's 17 event onsets differ from its 19 overlapping detections.

| Candidate | New episodes within windows (of 21) | Normal episodes per 100 eligible h | Alerted eligible normal rows | Role |
|---|---:|---:|---:|---|
| Raw dense autoencoder | 18 | 0.491 | 0.468% | Primary lead |
| Common residual dense AE | 16 | 0.263 | 0.222% | Low-burden complementary vote |
| Common residual PCA | 13 | 0.643 | 0.327% | Interpretable statistical vote |
| Native residual One-Class SVM | 17 | 0.701 | 0.573% | Sensitivity challenger vote |
| AND (3/3) | 13 | 0.088 | 0.076% | Independent confirmation |
| Recipe diagnostic | 6 | 0.000 | 0.000% | Conformance, not a vote |

Primary lead was chosen by ranking qualified candidates on new event onsets on shared support, then lower normal alarm frequency. B had superior overall normal monitoring behavior relative to A in the reviewed experiments; historical A/B total-rate comparisons involve different normal test populations. The historical B recipe and AND support is not identical to raw dense. These are exploratory benchmark results, not a blind holdout.

The residual ensemble uses three different algorithm families: statistical subspace, nonlinear reconstruction and kernel support. Common residual features permit comparable inputs across A/B; native B SVM retains two additional variable channels. Avoid redundant votes by correlated copies of the same model family. Phase 5 also calibrated OR, majority, and empirical training rank fusion using normal validation only. Rank scores are not probabilities. Raw dense was kept outside the voting core to preserve its distinctive behavior.

## Frozen decision

- **Primary:** `raw_dense` (Phase 4 `dense_autoencoder__raw`), 20 raw predictors, validation-calibrated limit and original persistence.
- **Confirmation:** `vote_and` from `common_pca`, `common_dense`, `native_svm`; all three component alerts must be active, one sample of additional persistence. Three votes for three samples trigger critical escalation; clearing after three eligible non-trigger observations per frozen alarm manager. No requirement that raw AE concur.
- **Recipe:** separate reference rule; not a vote and cannot suppress primary alerts.
- **Retrospective:** `batch_pca` (11 summary features); explicitly completed, contiguous, fully observed batches only.

Selected Experiment B profile was registered once before independent scoring, with source/config/model/benchmark fingerprints. It is not automatically updated based on new scores. Exact model/scaler limits and runtime are in the retained local fitted manifests.

## Independent decision review

The 25-batch cohort met its size and coverage criteria. Primary detected 18/20 events but aggregate normal burden failed. AND detected 15/20 events and met both aggregate budgets, but operator frequency 1.0435 exceeded the 1.0 limit. Retrospective PCA met the faulty detection target (9/10) and failed normal flagging (5/15). Neither online policy met its complete gate. Keep the architecture as the **frozen V1 research prototype**; do not promote it to operational use or recalibrate against this cohort.

The primary and confirmation event union reached 20/20 only as a descriptive post hoc finding. It is not a new implemented OR policy. The comparative analysis supports continued independent-channel investigation, not proof that adding a vote causally improves performance.

Read [Independent validation](INDEPENDENT_VALIDATION.md) and [model cards](model_cards/README.md).
