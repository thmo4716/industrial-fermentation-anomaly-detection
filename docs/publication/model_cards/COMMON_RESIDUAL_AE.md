# Model card — common residual dense autoencoder

- **ID:** `common_dense` / Phase 4 `dense_autoencoder__common_residual`, Experiment B. Nonlinear reconstruction AND vote.
- **Inputs:** same 13 common elapsed-tick z residual predictors as [common residual PCA](COMMON_RESIDUAL_PCA.md). Training-only golden reference and frozen model scaling; unsupported/missing residuals unavailable.
- **Method:** sklearn MLPRegressor, 32–6–32 hidden widths, ReLU/linear, Adam 60 epochs, batch 256, lr 0.001, alpha 0.0001, seed 42, capped 12,000 balanced training examples. MSE standardized reconstruction error, validation-based threshold and 3 contiguous strict exceedances.
- **Explanation:** squared standardized per-feature reconstruction errors / feature count, sum is MSE, not root cause.
- **Historical exploratory:** 16/21 new events; 0.263 normal episodes/100h; 0.222% normal alert fraction; ~98.8% normal and 99.6% faulty coverage.
- **Independent:** no supplied standalone aggregate metrics; do not infer individual sensitivity from AND results.
- **Limitations:** reconstruction can be good for unseen faulty behavior, correlated input errors, imprecise normal reference with heterogeneous strategies; not a probability or live validated system.

See [system card](SYSTEM.md), [AND card](AND_CONFIRMATION.md).
