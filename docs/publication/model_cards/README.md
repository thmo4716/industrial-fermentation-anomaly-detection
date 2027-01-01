# Version 1.0 model cards

These cards describe the frozen local research profile, not distributed weights. Each is scoped to the simulated IndPenSim benchmark and new simulated cohort.

| Card | Scope |
|---|---|
| [System](SYSTEM.md) | Intended use, global data/evaluation, limitations and governance |
| [Raw dense AE](RAW_DENSE_AE.md) | Primary online detector |
| [AND confirmation](AND_CONFIRMATION.md) | Independent alarm policy (includes 3 core detector cards) |
| [Common residual PCA](COMMON_RESIDUAL_PCA.md) | Core statistical detector |
| [Common residual dense AE](COMMON_RESIDUAL_AE.md) | Core reconstruction detector |
| [Native residual One-Class SVM](NATIVE_RESIDUAL_SVM.md) | Core kernel detector |
| [Recipe conformance](RECIPE_CONFORMANCE.md) | Stand-alone diagnostic |
| [Retrospective PCA](BATCH_PCA.md) | Completed-batch screening |

Shared data, safety considerations, calibration policy and frozen runtime in [system card](SYSTEM.md), [architecture](../ARCHITECTURE.md), [validation](../INDEPENDENT_VALIDATION.md). Individual core components were historical comparators in Phase 5; independent component-level aggregate results were not provided and are not manufactured here.
