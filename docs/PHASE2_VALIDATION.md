# Validation of this extension

The Phase 1 artifacts used for design were the reviewed 37-column configuration,
data profile, batch metadata and event summaries. Full process sensor Parquet
files remain on the user's PC; no sensor values or performance results are
fabricated and distributed.

## Checks performed before packaging

- All Python sources and all notebook code cells compiled.
- Seven automated unittest tests passed, including synthetic Parquet
  ingestion/feature export, partition integrity, invalid-grid/missing-input
  detection, training-only scaler/reference isolation, lag/rolling prefix
  invariance, unsupported-reference handling, cumulative feature batch
  reset and retrospective separation.
- All four notebooks' code cells executed on synthetic fixtures using the
  generated feature files.
- Real uploaded 113,935-row batch metadata validated: 100 batches;
  Experiment A 20/5/5/60/10 and Experiment B 60/15/15/10 as specified.
  With the five-training-batch support rule, last supported elapsed time
  is 230 h (A) and 250 h (B), based on genuine batch coverage.
- Full-size command-line smoke test: true metadata with **synthetic sensor
  values**, 113,935 rows and 100 batches, five input Parquet parts.
  Both split and build commands succeeded; 20 raw, 180 temporal and 9
  domain candidates, with 60 reference-derived candidates and 148
  retrospective candidates per experiment when all 20 raw variables
  vary in training. Export size approximately 306 MB in the synthetic
  test; actual size and run time will depend on local data and hardware.
- No actual raw sensor array was accessed here, so real-data runtime,
  scaling counts, feature distributions and the quality of the generated
  reference profiles must be verified locally. No models or fault
  thresholds were fitted.

The prior exploratory analysis examined the full benchmark, and the fault
schedule is known. The reserved test set is held out from subsequent model
fitting/tuning, not a genuinely blind external test. Avoid using its
results to make iterative modeling decisions; an independent simulated
or real-world benchmark would be needed for independent validation.
