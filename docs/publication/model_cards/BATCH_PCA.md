# Model card — retrospective completed-batch PCA

- **ID:** `batch_pca`, Phase 3 Experiment B frozen V1. Screening model, never online predictor.
- **Input:** 11 features (duration, cumulative nominal sugar feed, DO mean/SD, OUR mean, CER mean, temperature SD, pH SD, base/cooling flow means, final vessel volume), train-only scaling. Explicit completed-batch flag with contiguous and fully observed telemetry required; otherwise unavailable.
- **Model:** PCA fit on normal completed training batches (60 B batches), 90% explained variance target, max 5 components subject to effective rank. T² and SPE, empirical batch-level validation limits, no temporal persistence; risk budget ≤20% normal calibration batches flagged.
- **Historical exploratory:** 10/10 faulty and 2/15 normal flagged.
- **Independent:** 25/25 eligible; 9/10 faulty flagged, 5/15 normal flagged. Sensitivity 90%, specificity 66.7%, precision 64.3%, F1 75.0% under the designed cohort prevalence. True negatives 10, false negatives 1. No evidence of production precision.
- **Acceptance:** coverage and faulty detection pass; 33.3% normal flagging exceeds 20%; overall NOT MET.
- **Explanation:** batch feature-level T²/SPE contributions characterize multivariate deviations but do not establish quality, sterility, yield or release.
- **Use:** retrospective research screening only. Not a batch release, contamination or process safety criterion. Incomplete batches never scored as complete.

See [system card](SYSTEM.md), [validation report](../INDEPENDENT_VALIDATION.md).
