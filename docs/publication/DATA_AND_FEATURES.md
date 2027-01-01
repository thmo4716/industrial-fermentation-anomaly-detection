# Data lineage, batch splits and feature contract

![Data flow from historical batch-level train/calibration/benchmark splits to frozen scoring of a separate independent campaign](figures/data-workflow.png)

## Source populations

The benchmark is IndPenSim, a simulated 100,000 L fed-batch penicillin process. The original 100-batch dataset is referenced in [Data attribution](ATTRIBUTION_AND_RIGHTS.md). Phase 1 corrected the reported irregular CSV header and validated the processed 113,935 observations and 37 process/metadata columns. The project uses online process telemetry, not the full Raman spectra. The second cohort was generated with the separate IndPenSim V2.01 MATLAB working-copy extension (reported local version); 25 runs were planned and logged. The full campaign audit and exact runtime should be archived locally, not represented as independently checked here.

## Partitioning — normal batch fitting only

| Experiment | Train | Calibration | Normal benchmark | Cross-strategy normal test | Fault benchmark |
|---|---|---|---|---|---|
| A | 1–20 | 21–25 | 26–30 | 31–90 | 91–100 |
| B | 1–20, 31–50, 61–80 | 21–25, 51–55, 81–85 | 26–30, 56–60, 86–90 | None | 91–100 |

Recipe historical IDs 1–30, operator 31–60, PAT 61–90; 91–100 fault designated. No random row split. Phase 2 fits per-experiment reference and scaler from train only. B pools three strategies rather than fitting separate strategy-specific references. Historical faults were not used in fitting or calibration but historical benchmark results informed selection. New validation IDs 101–125 are not part of training, calibration or feature fitting. Pilot IDs are excluded.

## Input feature whitelist

Canonical keys: batch (positive integer), time_hr (elapsed hours), tick (positive integer, time_hr / 0.2). Keys/labels/strategy flags are not features. Values retain verified source units and signs: temperature in Kelvin, oxygen in off-gas as fraction (~0.19 not 19), negative broth dump flows preserved. Other source units are documented in the Phase 2 variable dictionary and config; avoid guessing ambiguous units.

| Alias | Process meaning | Block |
|---|---|---|
| aeration | Air delivery | Raw, recipe |
| sugar_feed | Carbon substrate feed | Raw, native residual |
| acid_flow | Acid addition | Raw, common/native residual |
| base_flow | Alkali addition | Raw, common/native residual |
| cooling_flow | Cooling utility | Raw, common/native residual |
| heating_flow | Heating utility | Raw, common/native residual |
| water_injection | Water addition | Raw, recipe |
| head_pressure | Vessel pressure | Raw, recipe |
| broth_dump | Broth removal | Raw, recipe |
| dissolved_oxygen | Dissolved oxygen measurement | Raw, common/native residual |
| vessel_volume | Broth volume | Raw, common/native residual |
| vessel_weight | Vessel/broth weight | Raw, common/native residual |
| ph | Broth pH | Raw, common/native residual |
| temperature | Broth temperature | Raw, common/native residual |
| co2_offgas | Off-gas carbon dioxide | Raw, common/native residual |
| paa_feed | Phenylacetic acid feed | Raw, native residual |
| oil_feed | Oil feed | Raw, recipe |
| our | Oxygen uptake rate | Raw, common/native residual |
| o2_offgas | Off-gas oxygen fraction | Raw, common/native residual |
| cer | Carbon dioxide evolution rate | Raw, common/native residual |

The model uses raw 20, common 13 residual z features and B native 15 residual z features. The original dataset includes offline assays, simulator-only states and globally constant channels which are not online predictors. The 5 recipe variables have separate rule behavior. Ground truth `fault_batch` and `fault_active` are kept in metadata/label files only.

## Feature engineering

- Raw online data and per-batch causal transforms: lag 1 and 5, one-step rates, trailing full 1/4/8 h windows; warm-up rows are unavailable. Temporal/domain features are research explorations, not automatically concatenated into the frozen raw/residual predictors.
- Golden reference by elapsed tick: training median, 5th/95th quantiles, SD, support count. Minimum 5 distinct training batches; floor max(1% global training SD, 1e-8) regularizes small tick SD. No future interpolation/extrapolation. In-sample reference residuals can be optimistic.
- Domain features include approximate causal cumulative inputs (right-endpoint integration), total control effort, and summaries. No unverified unit conversion; ratio features with uncertain physical units default off.
- Frozen batch PCA 11 features: duration, cumulative nominal sugar feed, DO mean and SD, OUR mean, CER mean, temperature SD, pH SD, base/cooling means, last vessel volume. Must wait for explicit completion. These are not online features.

Phase 2 produces keys-aligned metadata, raw, temporal, domain, reference, residual, batch feature tables, scalers and split/coverage audits. Canonical schema is `config/feature_config.yaml`; see `docs/phase2_variable_dictionary.md` for original data mapping.

## Independent telemetry and truth

MATLAB campaign generator separately exports telemetry, truth, and a provenance table; source/native files and manifest retained locally. Only canonical sensor telemetry enters scoring. Truth has binary constant per-batch designation and active-at-tick label; a new event is an uninterrupted positive interval. Native fault codes 1–5: aeration, back pressure, substrate, base, coolant; two batches each. PAT here is simulator-native mode, not proof of real Raman sensor performance. Fault label windows reflect programmed disturbance, not every physiological downstream effect.

See [technical architecture](ARCHITECTURE.md) and [independent validation](INDEPENDENT_VALIDATION.md).
