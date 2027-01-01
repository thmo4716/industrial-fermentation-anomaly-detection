# Industrial Fermentation Anomaly Detection

**A reproducible, domain-informed research monitoring system for simulated industrial penicillin fermentation.**

**Thomas Mooney** · MS Data Science, University of Colorado Boulder  
*Python • multivariate SPC • machine learning • process analytics • Streamlit*

**Version 1.0 research prototype** — independent simulated evaluation completed; full research acceptance criteria were not met. Not a production control or batch-release system.

## 

## The engineering problem

Industrial fermentation is a dynamic biological process. Changes in feed, oxygen transfer, temperature, and control strategy may be intentional or may indicate a process fault. A useful monitoring system must detect abnormal trajectories early without flooding operators with alarms for legitimate process variation.

This project builds a complete anomaly detection workflow using [IndPenSim](https://doi.org/10.17632/pdnjz7zz5x.1), a simulated 100,000 L fed-batch penicillin benchmark. It compares statistical and ML detectors, selects complementary channels, freezes the research configuration, and evaluates new simulator runs without model refitting.

## 

## Results at a glance — independent simulated campaign

|Metric|Primary dense AE|AND confirmation|Recipe diagnostic|
|-|-:|-:|-:|
|New fault events detected|**18/20 (90%)**|**15/20 (75%)**|8/20 (40%)|
|Median detection latency, detected events only|24 min|24 min|24 min|
|Normal alarm episodes per 100 eligible hours|1.86|**0.61**|0.00|
|Normal eligible observations in alert|2.62%|**0.61%**|0.00%|
|Normal / faulty monitoring coverage|100% / 100%|100% / 100%|100% / 100%|
|Full online research gate|Not met|Not met|Diagnostic only|

**25 newly simulated batches • 28,750 observations • 20 fault windows.** Normal cohort: five recipe, five operator, five PAT batches. Fault cohort: two recipe-controlled batches in each of five native fault types.

The primary detector met the event sensitivity target but exceeded both aggregate normal-alarm budgets. The ensemble reduced normal alarm episodes from 64 to 21, passed aggregate criteria, but narrowly missed the operator strategy frequency budget (1.043 episodes/100 h vs 1.0). Retrospective PCA flagged 9/10 faulty batches and 5/15 normal batches; the latter exceeded the ≤20% research target.



![Grouped bars showing the count of new fault events detected by each monitoring channel for aeration, back pressure, substrate, base and coolant faults](docs/publication/figures/fault-detection.png)



The channels were complementary: 13 events detected by both, five by the primary alone, and two by confirmation alone. All 20 were detected by at least one channel **in a descriptive post hoc comparison**, not a separately validated OR policy. Normal-alarm rates increased compared to the reviewed historical benchmark; the result identifies a cross-strategy robustness limitation, not proven distribution-shift causality.

[Independent validation report](docs/publication/INDEPENDENT_VALIDATION.md) · [Model selection report](docs/publication/MODEL_SELECTION.md) · [Aggregate result tables](docs/publication/results/README.md)

## Monitoring architecture

![System schematic showing canonical telemetry branching to the raw dense AE, frozen residual ensemble, recipe diagnostic and completed-batch PCA, then the read-only dashboard](docs/publication/figures/architecture.png)



* **Primary:** dense autoencoder on 20 standardized raw process variables.
* **Independent confirmation:** AND vote from common-residual PCA, common-residual dense autoencoder and native-residual One-Class SVM.
* **Recipe diagnostic:** separate reference-based conformance rule; no ensemble vote.
* **Completed-batch assessment:** retrospective PCA using 11 domain-derived features, never an input to real-time decisions.
* **Explainability:** ranked PCA T²/SPE, reconstruction-error contributions, local SVM sensitivity and physical golden-batch deviations. Contributions are diagnostic clues, not validated root causes.
* **Deployment:** immutable artifact manifests, pointwise/prefix-causal inference, alarm persistence, batch boundaries and missing-support handling.



## Interactive Fermentation Monitoring Dashboard


![Industrial fermentation monitoring and anomaly diagnosis](docs/publication/figures/dashboard-demo.gif)

*Progressive replay of independent fermentation batch 116,
demonstrating anomaly detection, ensemble alarm escalation,
and process variable contribution analysis.*

The Streamlit application provides progressive batch replay, anomaly detection, ensemble confirmation, process diagnostics, and retrospective batch assessment.

## Online Anomaly Detection

![Independent batch fermentation anomaly monitoring](docs/publication/figures/dashboard-independent-replay.png)



\*Independent fermentation batch 116 at 101.4 hours. The primary dense autoencoder detects abnormal process behavior, while all three ensemble detectors agree and activate a critical confirmation alarm. Predictions are generated using frozen models without access to ground-truth fault labels.\*



## Explainable AI and Process Diagnostics

![Fermentation anomaly contribution analysis](docs/publication/figures/dashboard-independent-diagnostics.png)



\*Feature contribution analysis for the critical alarm transition at 100.8 hours. Off-gas carbon dioxide, oxygen uptake rate, off-gas oxygen, carbon dioxide evolution rate, and temperature provide diagnostic evidence consistent with the simulated aeration disturbance.\*



The dashboard is a research prototype using replayed simulation data and is not qualified for production process control or batch-release decisions.



## Project lifecycle

|Phase|Work completed|
|-|-|
|1 · Data engineering|Source CSV schema inspection, correction, validation and exploratory characterization|
|2 · Features|Batch-level partitions, golden-batch reference, aligned residuals, temporal and retrospective features|
|3 · Statistical baselines|Univariate and recipe monitoring, raw/residual PCA, Hotelling T² and SPE|
|4 · ML comparison|Isolation Forest, One-Class SVM, dense AE, LSTM exploration and retrospective models|
|5 · Ensemble|Voting and rank fusion, validation-based calibration, alarm management, contribution analysis and selection|
|6 · Frozen inference|Manifest-verified scoring, replay parity, Streamlit and independent simulator evaluation|
|Publication|Reproducibility guide, model cards, independent evaluation, risk and limitation documentation|

[Data workflow](docs/publication/DATA_AND_FEATURES.md) · [Architecture and methods](docs/publication/ARCHITECTURE.md) · [Model cards](docs/publication/model_cards/README.md)

## 

## Quick start

The repository contains research code and configuration; it intentionally does not distribute raw process/Raman data, the MATLAB simulator, generated prediction files, or fitted model binaries. The aggregate reports and figures are readable immediately, subject to the source-use review described in [Data attribution](docs/publication/ATTRIBUTION_AND_RIGHTS.md).



For an existing, completed local Phase 1–6 repository:

```bat
conda activate indpensim
python -m unittest discover -s tests -p "test\\\\\\\_phase6\\\\\\\*.py" -v
python scripts/check\\\\\\\_publication.py
```

For the dashboard (use a separate environment to avoid changes to the scoring environment):

```bat
conda create -n indpensim-dashboard python=3.11 -y
conda activate indpensim-dashboard
python -m pip install -r requirements-phase6-dashboard.txt
python -m streamlit run app/fermentation\\\\\\\_monitor.py
```

The app requires locally generated Phase 6 profile and prediction artifacts; choose an available replay or independent run. A clean public clone will need authorized source data and the earlier phase procedures to generate them. See the [reproducibility guide](docs/publication/REPRODUCIBILITY.md) for the full sequence and version constraints. Do not re-register or recalibrate the completed V1 profile.

## 

## Repository navigation

|Path|Role|
|-|-|
|`src/data/`, `src/features/`|Source handling, batch partitions, feature builders|
|`src/monitoring/`, `src/ml\\\\\\\_monitoring/`|Statistical and ML model development|
|`src/ensemble\\\\\\\_monitoring/`|Voting, alarm policy and explanation|
|`src/deployment/`, `app/`|Frozen inference, validation and dashboard|
|`config/`, `notebooks/`, `tests/`|Reproducible configuration, notebooks 01–20, automated tests|
|`docs/PHASE2.md` – `docs/PHASE6.md`|Historical execution guides|
|`docs/publication/`|Current V1 documentation and aggregate evidence|

## 

## Limitations and responsible use

* Simulation, not measured production data; no wet-lab or GMP validation.
* Independent simulation was attested and checked for obvious reuse, not mathematically proven or externally audited. The full campaign audit console output was not supplied for publication review.
* 15 normal and 10 faulty independent batches are limited sample sizes; faults are clustered within batches. Confidence intervals resample batches, not timepoints.
* Fault events are defined from simulator active windows; faults occur only under recipe control in the new cohort. Variable-duration, compound faults and transfer to real instrumentation are untested.
* Historical benchmark outcomes informed model selection. Never characterize it as an unseen final holdout.
* Do not use anomaly scores for automated process control, product release, safety decisions or root-cause confirmation.

Read the [system model card](docs/publication/model_cards/SYSTEM.md), [limitations and V2 roadmap](docs/publication/ROADMAP.md), and [reference/rights notes](docs/publication/ATTRIBUTION_AND_RIGHTS.md).

## 

## Citation

This project is a separate analytical study of IndPenSim, not the original simulator. Cite the benchmark dataset (Goldrick, 2019, DOI [10.17632/pdnjz7zz5x.1](https://doi.org/10.17632/pdnjz7zz5x.1)) and its methods paper ([Goldrick et al., 2019](https://doi.org/10.1016/j.compchemeng.2019.05.037)). See [references](docs/publication/ATTRIBUTION_AND_RIGHTS.md) for the foundational simulator paper and the source/redistribution distinctions.

