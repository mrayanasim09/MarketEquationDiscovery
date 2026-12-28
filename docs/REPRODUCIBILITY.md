# Reproducing the results

```bash
git clone https://github.com/mrayanasim09/MarketEquationDiscovery
cd MarketEquationDiscovery
./reproduce.sh
```

`reproduce.ps1` does the same on Windows. Both need Python 3.12 or newer, install the packages into `.venv`, and run the corrected benchmark (v2.2). It takes under an hour on an Apple Silicon laptop.

## What to expect

- Results go to `experiments/results/v2_2/`. They are too large for the repo and are not included.
- The run stops if results already exist there, or if `src` or `data/processed` has uncommitted changes.
- File hashes differ between runs even when the forecasts agree, because each file stores its run ID and timestamp.
- `statsmodels` prints convergence warnings for some models. If a model cannot be fitted, the run uses the persistence forecast and marks the row in the `fallback` column.

## The paper's v2.1 results

The paper reports the earlier v2.1 run, which took 19.6 hours with Python 3.14. Its engine contained errors and was removed; the last version is in commit `9deb0a6`. Even that version does not reproduce the saved GNN results, because the graph construction had already been corrected.

With the saved v2.1 result files in place, these commands rebuild the figures, tables and paper:

```bash
.venv/bin/python -m src.models.analyze_v2_1_results
.venv/bin/python -m src.models.generate_v2_1_manuscript   # figures
.venv/bin/python -m src.models.paper_tables               # tables in paper/manuscript.md
.venv/bin/python paper/build.py                           # LaTeX, PDF and Word; needs pandoc and xelatex
```

Edit only `paper/manuscript.md`. The build script overwrites the other copies.
