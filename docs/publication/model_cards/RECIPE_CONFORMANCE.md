# Model card — recipe conformance diagnostic

- **ID:** `recipe`, Phase 3 Experiment B. Independent rule, not ensemble voter, not fault classifier.
- **Inputs:** aeration, water injection, head pressure, broth dump, oil feed. These programmed variables were selected for reference-based conformance. Retain original physical units/sign.
- **Method:** elapsed-tick normal training median, max normalized absolute deviation, denominator max(positive reference scale, training max deviation or configured absolute tolerance). No engineering tolerances established, so frozen training references/normal validation threshold are research guardrails. Strict exceedance persists for three eligible observations; unsupported tick/required variable unavailable.
- **Historical exploratory:** 6/21 new events, zero normal episodes over eligible historical exposure.
- **Independent:** 8/20 new events (40%): four aeration and four pressure, zero substrate/base/coolant. Median detected latency 0.4h, 100% coverage; 0 normal episodes and 0/15 normal batches flagged across 3,450 normal eligible hours. Zero observed normal alarms does not prove universal specificity.
- **Acceptance:** diagnostic only; not subject to raw/confirmation research gate. Retain for limited conformance context. Recipe departures can be legitimate intervention and similar trajectories can have faults outside its monitored variables.

See [system card](SYSTEM.md).
