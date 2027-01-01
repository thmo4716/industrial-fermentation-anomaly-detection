# Model card — raw dense autoencoder (primary)

- **ID:** `raw_dense` / Phase 4 `dense_autoencoder__raw`, Experiment B, frozen V1.
- **Task:** pointwise unsupervised reconstruction anomaly detection, primary evidence. Non-probabilistic output; not a classifier calibrated on fault prevalence.
- **Inputs:** all 20 approved raw online sensors/manipulated variables, standardized with model's frozen normal training center/SD. Batch, clock and labels excluded as predictors.
- **Model:** sklearn MLPRegressor, 32–6–32 hidden layers, ReLU/linear output, Adam, 60 epochs, batch 256, lr 0.001, alpha 0.0001, seed 42, up to 12,000 balanced training rows. Learns input reconstruction; score mean squared standardized error, not the training optimization objective.
- **Calibration:** normal validation empirical quantile; original frozen positive limit, strict exceedance for three contiguous eligible observations (not backdated). Missing required inputs are unavailable; gap/batch resets. No residual reference dependency for raw score.
- **Explanation:** per-feature squared standardized reconstruction error divided by input count; ranks support investigation, not root cause.
- **Historical exploratory:** 18/21 new events; 0.491 normal episodes/100h; 0.468% normal alert fraction.
- **Independent:** 18/20 new events (90%); 100% coverage; median 0.4h detected latency; 64 normal episodes / 3,450h = 1.855/100h; 452/17,250 normal alerted rows = 2.620%; 11/15 normal batches with at least one alert. Event CI 79.17–100%, rate CI 0.812–3.217. Missing first substrate fault in both substrate batches; coolant median 6.4h. Normal operator and PAT both exceed budgets.
- **Acceptance:** event criterion and coverage pass; normal aggregate and strategy criteria fail; overall NOT MET. Retain as sensitive primary research detector; do not suppress it via confirmation or deploy for process control.

Shared intended use, limitations, training partition and governance: [system card](SYSTEM.md).
