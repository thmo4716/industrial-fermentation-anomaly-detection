# Phase 6 extension validation

The real user's Phase 5 reports informed architecture selection. Full trained
models and actual raw IndPenSim data are local to the user and were not available
to execute Phase 6 here.

## Verified in the development environment

- 13 standard-library unittest cases passed, covering schema and label
  separation, malformed inputs, missing data and incomplete batches, exact
  historical trajectory/prefix detection, independent provenance, truth-key
  alignment, cluster bootstrap, small-cohort gate failure, frozen artifact
  verification, and causal prefix invariance.
- Existing synthetic Phase 2–5 integration fixture: historical replay of normal
  batch 26 and fault-designated batch 91 each passed 34 score/flag/severity
  parity checks, including retrospective T²/SPE. Prefix versus full-run
  scoring agreed for both. These are fixture checks, not the user's actual
  IndPenSim benchmark performance.
- The synthetic fixture's selection lead differs from the real study; strict
  production CLI registration correctly rejected that mismatch. The integration
  test harness called the lower-level loader with its explicit test-only
  recommendation check disabled to exercise the chosen architecture. The
  shipped CLI never disables this check.
- Exercised the independent-validation reporting path using two deliberately
  modified synthetic fixture batches. This was a software test, NOT new
  independent simulations. The minimum cohort gate correctly failed; no
  scientific conclusion is drawn from these test values.
- Verified console replay, prediction file hashes, no-overwrite guard,
  and executed notebook 20 code cells on the synthetic historical replay.
- Dashboard script compiled; saved-data/plot paths executed using a
  noninteractive widget stub at the end of a fault replay. Streamlit is not
  installed in this development environment, so real browser layout and widget
  interactions were not runtime-tested. Use the separate dashboard environment
  locally and verify the application on your actual artifacts.
- A nonfatal pandas FutureWarning occurred while concatenating event tables in
  one synthetic report; all checks and reports completed.

The scoring environment used here is Python 3.12/pandas 2.2.3, not the user's
Python 3.11/pandas 3.1.2 runtime. Phase 6 inherits the user's corrected frozen
Phase 5 policy and uses read-only array operations or explicit copies for
new array mutations. Local unit tests and historical replay parity are the
required verification steps before independent predictions. Do not modify
predecessor code or dependencies to make a parity mismatch disappear.
