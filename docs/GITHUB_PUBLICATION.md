# GitHub publication checklist

1. Verify the local replay from both a held-out normal and fault-designated
   batch; preserve parity results.
2. Add actual dashboard screenshots, not mock results. Demonstrate a time
   cursor before/after a process deviation, the two independent channels,
   and a transition explanation; add image alt text and clear research labels.
3. Review docs/PORTFOLIO_README.md and adapt to your existing README. Include
   actual independent research results only after they exist, with cohort
   counts, gate failures and uncertainty.
4. Commit source, test, notebook, configuration and documentation files.
   Strip generated notebook outputs containing data or large plots if necessary.
   Check git status and git diff --stat before committing.
5. Never commit source simulation datasets, private records, provenance,
   serialized model artifacts, secrets, environment caches or generated
   Parquet. Verify rights to distribute any selected reports, plots or
   source material. For publicly accessible new data, cite the dataset source
   and applicable terms; do not assume permission from accessibility.
6. Suggested gitignore additions (adapt, do not replace an existing file):

       data/
       *.joblib
       *.keras
       *.parquet
       __pycache__/
       .ipynb_checkpoints/
       .pytest_cache/
       .env
       .venv/

   If data placeholders or documentation are intentionally tracked, preserve them.
   Ignore patterns do not remove files already tracked; inspect before publishing.

Suggested commits:
- Implement frozen Phase 6 inference and parity-tested replay
- Add independent cohort registration and validation reports
- Add Streamlit dashboard and portfolio documentation
- Record independent research evaluation (only after new data and validation)
