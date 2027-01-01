# Model card — AND confirmation policy

- **ID:** `vote_and`, Phase 5 Experiment B, frozen V1. No additional estimator training after component fit.
- **Inputs:** already-persisted alerts and availability from [common residual PCA](COMMON_RESIDUAL_PCA.md), [common residual dense AE](COMMON_RESIDUAL_AE.md), [native residual One-Class SVM](NATIVE_RESIDUAL_SVM.md). Core chosen for distinct algorithm families on historical evidence. Raw primary and recipe are NOT core votes.
- **Decision:** all core rows eligible; 3/3 alerts for one additional sample; warning maintained with causal state; escalate after three successive 3-vote active eligible samples, clear after three eligible non-trigger samples. Partial votes may be advisory, not warnings. Missing support sets unavailable, resetting state (as do gaps/batch boundary). Confirmation can be active independently of raw primary.
- **Calibration:** feasible predeclared parameter grid on normal validation only, preserving predecessor thresholds; selected policy spec registered before new independent scoring. Vote count, empirical rank fusion comparison and severity are not probabilities.
- **Historical exploratory:** 13/21 new events; 0.088 normal episodes/100h; 0.076% normal alerted rows.
- **Independent:** 15/20 (75%) new events; 100% coverage; median 0.4h detected latency; 21/3,450h = 0.609 episodes/100h; 105/17,250 normal alerted rows = 0.609%; 8/15 normal batches with an alert. Event CI 58.33–94.12%, rate CI 0.231–1.101. Normal operator 12 episodes/1,150h = 1.0435, narrowly above 1.0. All aggregate normal gates and event target pass; strategy gate fails; overall NOT MET.
- **Complementarity:** detected the two substrate events missed by raw primary but missed five other windows; 13 both and 20/20 observed post hoc union. No evaluated OR policy or union burden estimate.
- **Explanation:** component votes, score ratios, transition contribution rankings and reference context; no root-cause claims.
- **Use limitation:** research confirmation channel only, does not qualify a process or supersede primary alerts.

Shared [system card](SYSTEM.md) and [validation report](../INDEPENDENT_VALIDATION.md).
