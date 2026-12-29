# Reproducing the results

```bash
git clone https://github.com/mrayanasim09/MarketEquationDiscovery
cd MarketEquationDiscovery
./reproduce.sh
```

`reproduce.ps1` does the same on Windows. Both need Python 3.12 or newer, install the packages into `.venv`, and run the benchmark that the paper reports (v2.3). It takes under an hour on an Apple Silicon laptop.

## What to expect

- Results go to `experiments/results/v2_3/`. The files behind the paper are attached to the [v2.3.0 release](https://github.com/mrayanasim09/MarketEquationDiscovery/releases/tag/v2.3.0).
- The run stops if results already exist there, or if `src` or `data/processed` has uncommitted changes.
- File hashes differ between runs even when the forecasts agree, because each file stores its run ID and timestamp.
- If a time-series model cannot be fitted, or its fit does not finish, the run uses the persistence forecast and marks the row in the `fallback` column.

## Rebuilding the paper

With the result files in place:

```bash
.venv/bin/python -m src.models.v2_2.robustness  # only if experiments/results/v2_3_robustness/ is missing; under an hour
.venv/bin/python -m src.models.v2_2.extensions  # only if experiments/results/v2_3_extensions/ is missing; under an hour
.venv/bin/python -m src.models.paper_figures   # paper/figures/
.venv/bin/python -m src.models.paper_tables    # tables in paper/manuscript.md
.venv/bin/python paper/build.py                # LaTeX, PDF and Word; needs pandoc and xelatex
```

Edit only `paper/manuscript.md`. The build script overwrites the other copies.
