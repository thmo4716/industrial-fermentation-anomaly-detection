# Model card — common residual PCA

- **ID:** `common_pca` / Phase 3 `common_residual_pca`, Experiment B. Statistical AND vote.
- **Inputs:** 13 common residual z features: acid/base/cooling/heating flow, dissolved oxygen, vessel volume/weight, pH, temperature, CO₂ off-gas, OUR, O₂ off-gas, CER. Training median and floored scale at elapsed tick, then frozen model scaling; missing/unsupported tick unavailable.
- **Method:** PCA on normal complete rows; configured 90% explained variance target, maximum 12 online components subject to numerical rank. Hotelling T² and SPE each thresholded from normal calibration; either strict exceedance with 3 consecutive eligible rows flags.
- **Interpretation:** T² distance in retained score subspace; SPE orthogonal residual energy. Contributions at transitions support physical investigation, not causal proof.
- **Historical exploratory:** 13/21 new events; 0.643 normal episodes/100h; 0.327% normal alert fraction; coverage ~98.8% normal and 99.6% faulty.
- **Independent:** component-level aggregates were not supplied for the reviewed Phase 6 cohort. AND policy performance is measured, not attributable to a single component. No separate acceptance claim.
- **Limitations:** linear subspace, normal reference variation, optimistic in-sample residuals, pooled strategies, rank/scale floor sensitivity, no production validation.

See [system card](SYSTEM.md) and [AND card](AND_CONFIRMATION.md).
