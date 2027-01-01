# Model card — native residual One-Class SVM

- **ID:** `native_svm` / Phase 4 `one_class_svm__residual`, Experiment B, kernel AND vote.
- **Inputs:** 15 native B residual z features: 13 common features plus sugar_feed and paa_feed residuals. Same frozen elapsed-tick reference and normal-training feature scaling.
- **Method:** RBF One-Class SVM, nu 0.05, gamma scale, balanced training cap 4,000 rows; monotone anomaly score 1 − score_samples / sum(dual_coef), not estimated prevalence. Frozen normal-validation limit, strict exceedance and three contiguous eligible observations. Missing/unsupported reference results unavailable.
- **Explanation:** local training-center single-feature replacement score drop, nonadditive, can be signed and does not identify causal mechanism.
- **Historical exploratory:** 17/21 new events, 19/21 overlaps; 0.701 normal episodes/100h; 0.573% normal alert fraction; ~98.8% normal and 99.6% faulty coverage.
- **Independent:** standalone aggregate metrics not supplied; measured AND policy results cannot establish component-specific performance.
- **Limitations:** kernel scaling and training cap, sensitivity to normal distribution, no probabilistic interpretation or production qualification.

See [system card](SYSTEM.md), [AND card](AND_CONFIRMATION.md).
