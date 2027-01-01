# Phase 2 variable dictionary

Names and units reproduce the source labels; availability and units are provisional until the simulator documentation is checked. Stable aliases are used in output Parquet files. The corrected ingestion schema is preserved unchanged.

| Alias | Source column | Source units | Group | Baseline |
|---|---|---|---|---|
| `aeration` | Aeration rate(Fg:L/h) | L/h | manipulated | Include (provisional) |
| `agitator` | Agitator RPM(RPM:RPM) | RPM | constant | Exclude |
| `sugar_feed` | Sugar feed rate(Fs:L/h) | L/h | manipulated | Include (provisional) |
| `acid_flow` | Acid flow rate(Fa:L/h) | L/h | manipulated | Include (provisional) |
| `base_flow` | Base flow rate(Fb:L/h) | L/h | manipulated | Include (provisional) |
| `cooling_flow` | Heating/cooling water flow rate(Fc:L/h) | L/h | manipulated | Include (provisional) |
| `heating_flow` | Heating water flow rate(Fh:L/h) | L/h | manipulated | Include (provisional) |
| `water_injection` | Water for injection/dilution(Fw:L/h) | L/h | manipulated | Include (provisional) |
| `head_pressure` | Air head pressure(pressure:bar) | bar | manipulated | Include (provisional) |
| `broth_dump` | Dumped broth flow(Fremoved:L/h) | L/h | manipulated | Include (provisional) |
| `substrate` | Substrate concentration(S:g/L) | g/L | simulation_state | Exclude |
| `dissolved_oxygen` | Dissolved oxygen concentration(DO2:mg/L) | mg/L | candidate_online | Include (provisional) |
| `penicillin` | Penicillin concentration(P:g/L) | g/L | simulation_state | Exclude |
| `vessel_volume` | Vessel Volume(V:L) | L | candidate_online | Include (provisional) |
| `vessel_weight` | Vessel Weight(Wt:Kg) | kg | candidate_online | Include (provisional) |
| `ph` | pH(pH:pH) | pH | candidate_online | Include (provisional) |
| `temperature` | Temperature(T:K) | K | candidate_online | Include (provisional) |
| `generated_heat` | Generated heat(Q:kJ) | kJ | simulation_state | Exclude |
| `co2_offgas` | carbon dioxide percent in off-gas(CO2outgas:%) | % (source label) | candidate_online | Include (provisional) |
| `paa_feed` | PAA flow(Fpaa:PAA flow (L/h)) | L/h | manipulated | Include (provisional) |
| `paa_offline` | PAA concentration offline(PAA_offline:PAA (g L^{-1})) | g/L (source label) | offline | Exclude |
| `oil_feed` | Oil flow(Foil:L/hr) | L/h | manipulated | Include (provisional) |
| `ammonia_offline` | NH_3 concentration off-line(NH3_offline:NH3 (g L^{-1})) | g/L (source label) | offline | Exclude |
| `our` | Oxygen Uptake Rate(OUR:(g min^{-1})) | g/min (source label) | candidate_online | Include (provisional) |
| `o2_offgas` | Oxygen in percent in off-gas(O2:O2  (%)) | % (source label) | candidate_online | Include (provisional) |
| `penicillin_offline` | Offline Penicillin concentration(P_offline:P(g L^{-1})) | g/L | offline | Exclude |
| `biomass_offline` | Offline Biomass concentratio(X_offline:X(g L^{-1})) | g/L | offline | Exclude |
| `cer` | Carbon evolution rate(CER:g/h) | g/h (source label) | candidate_online | Include (provisional) |
| `ammonia_shots` | Ammonia shots(NH3_shots:kgs) | kg | constant | Exclude |
| `viscosity_offline` | Viscosity(Viscosity_offline:centPoise) | cP | offline | Exclude |

## Metadata (not model inputs)

| Output field | Exact source column | Use |
|---|---|---|
| `batch` | Batch ID | Batch key |
| `time_hr` | Time (h) | Elapsed hours; grid key and reference alignment |
| `fault_active` | Fault reference(Fault_ref:Fault ref) | Candidate time-dependent fault reference; evaluation only |
| `control` | 0 - Recipe driven 1 - Operator controlled(Control_ref:Control ref) | Operating group verification |
| `pat` | PAT reference | Operating group verification |
| `batch_reference` | Batch reference(Batch_ref:Batch ref) | Identity cross-check |
| `fault_batch` | Fault flag | Batch-level fault designation; split/evaluation only |

The derived integer tick is elapsed time / 0.2 h. It and the identifiers are keys, not numeric predictors. No Raman channels enter Phase 2.
