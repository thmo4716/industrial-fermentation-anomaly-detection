# Independent simulated validation report — Version 1.0

**Evaluation:** `independent-01` · **Experiment:** B · **Status:** completed research evaluation; all three overall model gates NOT MET.  
**Evidence:** frozen Phase 6 acceptance report, online summaries, event/group metrics, bootstrap intervals, retrospective summary and executed Notebook 20. These are local user-generated simulator results. No recalibration was performed in this publication step.

## 1. Objective and design

Assess the already frozen Phase 5 recommendation under new, previously unscored simulated fermentation runs rather than the historical benchmark that influenced architecture selection. Native IndPenSim MATLAB working-copy campaign used distinct reference seeds 61000–85000 (increments of 1000), fixed 230 h runs and 0.2 h sampling. The design was specified before the formal score evaluation. Run log and plan agreed for all 25 batches; pilot MATs confirmed normal and aeration fault configurations. Only two formal individual source exports were inspected during the earlier review, and the full campaign audit console output is not supplied. Preserve the local audit output, MATLAB runtime, source hashes, provenance and prediction/validation manifests as private verification evidence. The validation CLI classification is independent_prediction, with user attestation and anti-reuse safeguards; this is not proof of blinded, stochastic or physical independence.

| Cohort | Batches | Observations | Monitored hours |
|---|---:|---:|---:|
| Normal recipe | 5 | 5,750 | 1,150 |
| Normal operator | 5 | 5,750 | 1,150 |
| Normal PAT | 5 | 5,750 | 1,150 |
| Fault-designated recipe | 10 | 11,500 | 2,300 |
| Total | 25 | 28,750 | 5,750 |

Each batch has 1,150 observations. Twenty native active windows span five fault types, with 1,340 active-fault rows. Fault-designated batch hours include pre-fault and post-fault observations. Pilots are not part of the cohort.

## 2. Evaluation protocol and metric definitions

1. Register the Experiment B profile before scoring new data; preserve predecessor hashes, exact estimator configurations and alarm policies.
2. Verify new batch IDs, seeds/run IDs, export fingerprints and no obvious duplicate trajectories. Separate telemetry (20 online process variables plus keys) and ground truth.
3. Score and save immutable predictions without fault labels. Use explicit batch completion for retrospective PCA.
4. Evaluate one-to-one aligned truth; do not refit, recalibrate or select a new policy using independent outcomes.

The operating unit is the batch, not the correlated observation. Primary and confirmation own- and joint-support results coincide in this cohort (100% coverage). Reported normal metrics use normal-designated batches, not normal segments within faulty batches.

| Metric | Definition |
|---|---|
| Coverage | Eligible observations / total observations (online); eligible completed batches / total (retrospective) |
| Normal episodes /100 h | New persistent alarm starts ÷ (eligible normal rows × 0.2 h) × 100 |
| Normal alert fraction | Normal eligible rows in an alert state ÷ eligible normal rows |
| New event fraction | Fault windows with a new alarm episode starting within their inclusive native active interval / all fault windows |
| Detected events | Any alert overlaps the active interval; already-active alerts are separately counted |
| Detection latency | First overlapping alert time − window start, among detected windows only; no imputation for misses |
| Completed-batch detection | Flagged faulty batches / all faulty batches; normal flagging uses all normal batches |

For the observed event results, every detected window also had a new onset; no detected windows were already active at the start. Report both coverage and detection to avoid hiding unavailable intervals. The online normal metrics concern alarm burden, not per-sample binary classification accuracy.

## 3. Acceptance gate results

| Prespecified research gate | Target | Raw dense AE | AND confirmation |
|---|---:|---:|---:|
| Cohort size and composition | 15 normal (5/strategy) + 10 faulty | Pass | Pass |
| Normal & fault coverage | ≥90% each | 100% / 100%, pass | 100% / 100%, pass |
| Aggregate normal episodes /100 h | ≤1 | 1.8551, **fail** | 0.6087, pass |
| Aggregate normal alert fraction | ≤1% | 2.6203%, **fail** | 0.6087%, pass |
| Each normal operating strategy: both alarm budgets and coverage | Same limits | **Fail** | **Fail** |
| New fault event rate | ≥80% primary; ≥50% confirmation | 18/20 = 90%, pass | 15/20 = 75%, pass |
| Overall research gate | All applicable criteria true | **NOT MET** | **NOT MET** |

Recipe conformance is a separate diagnostic, not subject to the primary/confirmation gate. Retrospective acceptance: ≥90% normal and faulty batch coverage (both 100%); ≥90% faulty batches flagged (9/10, pass); ≤20% normal batches flagged (5/15 = 33.3%, fail). **Retrospective overall gate NOT MET.** Criteria are explicitly research design choices, not plant operating specifications. Do not adjust them after observing results.

![Evaluation decision diagram identifies failures in normal alarm or normal batch flagging budgets](figures/validation-workflow.png)

## 4. Online outcomes

| Channel | New events | Median detected latency | Normal alert rows | Normal episodes | Normal batches flagged | Fault-designated batches with any alert |
|---|---:|---:|---:|---:|---:|---:|
| Raw dense AE | 18/20 | 0.4 h | 452/17,250 | 64 | 11/15 | 10/10 |
| AND confirmation | 15/20 | 0.4 h | 105/17,250 | 21 | 8/15 | 10/10 |
| Recipe diagnostic | 8/20 | 0.4 h | 0 | 0 | 0/15 | 4/10 |

An alert anywhere in a faulty batch does not necessarily indicate successful fault-event detection. The two ML channels have 100% score coverage; recipe coverage was also 100%. The ensemble reduced normal episode counts by 67.2% and normal alerted rows by 76.8% compared with the primary. Confirmation does not suppress primary alarms.

### Fault-type sensitivity and latency

| Type | Windows | Raw dense new events | AND new events | Recipe new events | Median latency AE / AND (h, detected only) |
|---|---:|---:|---:|---:|---:|
| Aeration | 4 | 4 | 4 | 4 | 0.4 / 0.4 |
| Back pressure | 4 | 4 | 4 | 4 | 0.4 / 0.4 |
| Substrate feed | 6 | 4 | 3 | 0 | 0.4 / 0.4 |
| Base flow | 4 | 4 | 2 | 0 | 1.6 / 0.9 |
| Coolant flow | 2 | 2 | 2 | 0 | 6.4 / 6.3 |

![Event detection counts by fault type](figures/fault-detection.png)

Both channels missed different substrate events: the primary missed the first substrate window in both substrate batches; the AND monitor detected those but missed later events and both first base-flow windows. Coolant alarms were much slower, consistent with a plausible thermal response mechanism; that hypothesis is untested. Recipe was sensitive to programmed aeration and pressure perturbations only in this cohort.

**Post hoc complementarity:** 13 both, 5 primary-only, 2 confirmation-only, 0 neither. Thus the observed union was 20/20, but no OR policy was separately calibrated or evaluated; union false-alarm rate is unknown. Do not present this as a validated 100%-sensitivity detector.

### Strategy-specific normal alarm burden

| Strategy | Raw dense episodes /100h | Raw dense alert fraction | AND episodes /100h | AND alert fraction |
|---|---:|---:|---:|---:|
| Recipe | 0.5217 | 0.2087% | 0.0000 | 0.0000% |
| Operator | 2.5217 | 4.3130% | **1.0435** | 0.9913% |
| PAT | 2.5217 | 3.3391% | 0.7826 | 0.8348% |

![Normal episode frequency and fraction of observations in alert against research limits by strategy](figures/strategy-alarm-burden.png)

The ensemble's operator group had 12 alarms / 1,150 eligible hours; its rate exceeded the limit by 0.0435. All recipe and PAT ensemble budgets passed. Raw dense failed both budgets for operator and PAT. No normal recipe budget failed for raw dense. This is not evidence of a code defect; deliberate process interventions and an altered distribution are hypotheses to test in V2.

## 5. Comparison with exploratory historical benchmark

| Detector | Historical event fraction | Independent event fraction | Historical normal episode rate | Independent rate | Historical alert rows | Independent alert rows |
|---|---:|---:|---:|---:|---:|---:|
| Raw dense AE | 18/21 (85.7%) | 18/20 (90.0%) | 0.491 | 1.855 | 0.468% | 2.620% |
| AND confirmation | 13/21 (61.9%) | 15/20 (75.0%) | 0.088 | 0.609 | 0.076% | 0.609% |

![Historical versus independent normal alarm episode rate and alert fraction](figures/historical-vs-independent.png)

Historical Phase 5 results used 15 normal and 10 fault-designated Experiment B benchmark batches; the 21 provisional historical events differ in composition/duration from the 20 independently simulated events. Own support is used for both analyses, and eligible exposure differs. Event detection percentages are descriptive, not paired improvements or evidence the model was modified. The higher burden on new normal batches suggests a robustness problem; feature-distribution shift is not established without further analysis.

## 6. Batch-level retrospective PCA

|  | Flagged | Not flagged |
|---|---:|---:|
| Fault-designated | 9 | 1 |
| Normal | 5 | 10 |

Sensitivity 90.0%; specificity 66.7%; precision 64.3%; F1 75.0%. These are descriptive batch-label metrics conditional on this particular cohort's deliberately enriched fault prevalence. 25/25 completed batches were eligible. False-positive flagging 33.3% exceeds the 20% criterion. Assessment is a screening aid, not release disposition.

## 7. Statistical uncertainty

95% descriptive percentile intervals, 2,000 whole-batch bootstrap replicates (seed 42). For event detection, cluster all windows from each sampled faulty batch; for normal burden, resample normal batches. Ratios are recalculated for each resample. These are not acceptance confidence bounds or exact binomial intervals.

| Metric | Raw dense 95% CI | AND confirmation 95% CI |
|---|---:|---:|
| Normal episodes /100 h | 0.812–3.217 | 0.231–1.101 |
| Normal eligible alert fraction | 0.568–5.346% | 0.203–1.119% |
| New event fraction | 79.17–100% | 58.33–94.12% |

Both event criteria passed on point estimates; the primary lower bound is slightly below 80%. AND's aggregate point estimates meet the limits but both upper bounds exceed 1 episode/100h and 1% respectively. Only 15 normal and 10 fault clusters were sampled; fault-specific counts (two batches each) are particularly imprecise. Do not treat 28,750 observations or 20 windows as independent replicates.

## 8. Conclusion and disposition

Freeze V1. Primary provides useful sensitivity with excess normal alarms; confirmation reduces burden and adds complementary signals but misses its operator-specific gate. Retrospective PCA is sensitive but has limited specificity. Recipe is a narrow diagnostic. **No full research qualification was achieved.** Use these results to define development questions for V2, not to retune or relabel V1. Any new policy requires development/calibration data separate from a genuinely new locked evaluation cohort.

No real-world plant control, production yield improvement, contamination detection, fault root-cause proof, safety assurance or release qualification is demonstrated.

See [model cards](model_cards/README.md), [reproducibility](REPRODUCIBILITY.md), [data attribution](ATTRIBUTION_AND_RIGHTS.md) and [source summaries](results/README.md).
