# System architecture and technical methods

![Frozen Experiment B monitoring architecture](figures/architecture.png)

## Data and inference contracts

Online input has `batch`, `time_hr`, optionally `tick`, and exactly the approved 20 process channels specified in the registered profile and [data dictionary](DATA_AND_FEATURES.md). Keys identify rows and join references; they are not ML inputs. Elapsed-tick reference is calculated for each supported (at least five normal training batches) tick. Original measurement units are preserved. Score scaling uses the frozen model's own means and standard deviations exactly once; source units are checked at ingestion/audit rather than guessed or converted during inference.

A standardized reference residual is `(x(t) − median_train(t)) / scale_train(t)`, where scale is training tick SD bounded below by the positive floor. Unsupported reference positions and missing required inputs are unavailable. Raw AE can remain eligible when reference-dependent detectors cannot. Reference join is by elapsed tick, not percentage of final batch duration.

## Monitoring algorithms

- **Univariate golden batch (development comparator):** normalize distance outside the empirical 5–95% envelope by reference scale; maximum across required features. The envelope is descriptive, not a validated process limit.
- **Recipe diagnostic:** maximum absolute deviation from train median divided by max(positive reference scale, maximum training deviation or configured absolute tolerance). Five programmed channels; frozen limit and online persistence. Not a vote or a direct proof of a controller fault.
- **PCA:** after train-only centering/scaling, project score `t = Pᵀ z`; Hotelling T² measures distance in the retained score subspace (sum of squared scores divided by retained eigenvalues); SPE is squared residual norm outside the subspace. Both have empirical validation limits, and either strict exceedance can initiate persistence. A score/limit ratio is a dimensionless evidence index, not a fault probability. PCA defaults: 90% explained variance target, at most 12 online or 5 retrospective components, subject to effective rank and actual fitted manifests.
- **Dense autoencoder:** scikit-learn MLPRegressor learns standardized input reconstruction with 32–6–32 hidden widths (bottleneck capped below feature count), ReLU hidden layers, linear output, Adam, batch size 256, 60 epochs, fixed random seed 42. Online score is MSE of standardized reconstruction; optimization loss includes regularization and is not identical to score. The registered primary uses the raw block; common residual AE is one vote.
- **One-Class SVM:** RBF kernel, nu 0.05, gamma scale, trained on normal data. Frozen anomaly score is the monotone complement of weighted kernel support similarity, `1 − score_samples / sum(dual_coef)`. This is not a probability or estimated fault prevalence.
- **Development challengers:** Isolation Forest (200 trees, ≤256 rows per tree, negative score_samples), optional LSTM reconstruction (10 contiguous samples ending at current tick; only final timestep MSE), OR/majority/rank fusion and batch IF/SVM. These were studied but are not V1 primary/confirmation channels.

## Thresholds, availability and alarm state

Phases 3/4 search a predefined empirical normal-validation quantile grid with ≤1 new episode per 100 eligible hours and ≤1% alert rows; retain the appropriate conservative calibration policy. Each online predecessor uses three consecutive eligible strict exceedances. First alarms are not backdated; gaps, unsupported reference, missing sensor data and batch boundaries reset persistence. Completed batch PCA uses a single score flag and separate validation limit.

Phase 5 calibration evaluates eligible aligned normal-validation scores only. All three core alerts must be available in the AND policy; one additional sample of 3/3 persisted votes raises warning. Three consecutive fully agreeing eligible votes while active escalate to critical; three eligible non-trigger observations clear the warning/critical latch. Subthreshold votes may be advisory (not alarm episodes). Missing support is unavailable, not zero evidence. The state machine is causal. The primary alert is independent and is never suppressed by a lack of confirmation.

## Explainability and retrospective analysis

- AE per-variable contribution = squared standardized reconstruction error divided by input dimension, summing to MSE.
- PCA T² and SPE contributions are same-tick decompositions of the corresponding score; retain signed contributions where appropriate.
- SVM contribution is local score reduction under single-variable replacement by training center, not exact additive attribution.
- Golden reference context gives measured value, reference median, positive scale and z-score. Inspect process dynamics, control commands, and multiple channels before postulating a fault mechanism.
- Retrospective PCA uses only explicitly completed contiguous fully observed batches; no future durations, final states or totals in online predictors. For incomplete/gapped/unsupported data retrospective assessment is unavailable.

## Frozen operation and interfaces

`src/deployment/pipeline.py` registers the predecessor chain, replays reviewed historical data, infers from canonical telemetry, validates a separate truth file, and simulates progressive console replay. Prediction artifacts are immutable and hashed; the validation directory is separate. `app/fermentation_monitor.py` reads saved predictions and references, verifies manifest hashes, and reveals the selected prefix. It never loads joblib estimators, communicates with instruments or issues actuator commands.

See [reproducibility](REPRODUCIBILITY.md), [system card](model_cards/SYSTEM.md) and [individual cards](model_cards/README.md).
