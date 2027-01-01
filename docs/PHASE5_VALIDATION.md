# Phase 5 extension validation

The implementation is exercised using the existing synthetic Phase 2/3/4
integration fixture (not the user's actual 100-run evaluation records).
Tests use standard-library unittest and the installed Phase 4 dependencies.
The local integration fixture does not have the optional TensorFlow LSTM
models fitted; Phase 5 reads only their saved score tables if present.
The user's actual LSTM artifacts were not available locally and must be checked
by running the Phase 5 commands in the existing indpensim environment.
The earlier uploaded CSV/JSON/notebook data were reviewed to choose candidates,
not used to simulate Phase 5 benchmark results.

## Verified checks

- 14 unit tests passed in the integration environment with Python 3.12,
  NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0.
- Full calibration and evaluation CLI runs completed for A and B against
  frozen synthetic predecessor artifacts. All four policy types were feasible
  on that fixture; this is not a prediction of real IndPenSim feasibility.
- Verified calibration export contains validation rows only, evaluation export
  contains held-out rows only, alert/critical support invariants, frozen
  manifest linkage and every generated artifact hash.
- Exact PCA/dense score recomputation and SVM diagnostic scoring executed
  during benchmark explanation, and output same-time diagnostics.
- Executed every Python code cell in notebooks 16–19 with both A/B settings
  using the fixture and a non-interactive matplotlib backend. Notebook
  results remain blank in the distributed extension for the user's local run.
- A duplicate evaluation invocation failed as expected; no overwrite.
- The fixture run emitted a nonfatal pandas FutureWarning during concatenation
  of event tables; both outputs and notebook checks completed.
