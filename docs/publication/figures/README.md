# Publication figures

- architecture, data-workflow, validation-workflow: original system diagrams, Graphviz DOT source and SVG/PNG renditions.
- fault-detection, strategy-alarm-burden, historical-vs-independent: actual aggregate report data, SVG/PNG.
- dashboard-historical-replay.webp: original supplied screenshot, historical batch 26 only; not an independent result.

Regenerate the three charts from curated aggregate CSVs using `python scripts/render_publication_figures.py` at repository root (matplotlib, pandas, NumPy required; overwrites chart files). Regenerate a diagram with Graphviz, e.g. `dot -Tpng -Gdpi=150 docs/publication/figures/architecture.dot -o docs/publication/figures/architecture.png` (and `-Tsvg` for vector). These tools do not regenerate inference or model scores. Preserve the original screenshot; capture additional actual views locally.
