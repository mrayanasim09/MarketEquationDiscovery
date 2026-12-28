# Reproducing the results

The recorded run used Python 3.14 on an Apple Silicon laptop and took 19.6 hours.

```bash
git clone https://github.com/mrayanasim09/MarketEquationDiscovery
cd MarketEquationDiscovery
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m src.models.validate_v2_1_contract
./reproduce.sh
```

`reproduce.ps1` does the same on Windows.

## What to expect

- The result files are too large for the repo and are not included.
- The engine stops if result files already exist in `experiments/results/v2_1/`.
- The graph construction was corrected after the saved run, so a new run gives different GNN results from those in the paper.
- File hashes differ between runs even when the forecasts agree, because each file stores its run ID and timestamp.

## Tables, figures and paper

With the result files in place:

```bash
.venv/bin/python -m src.models.analyze_v2_1_results
.venv/bin/python -m src.models.generate_v2_1_manuscript   # figures
.venv/bin/python -m src.models.paper_tables               # tables in paper/manuscript.md
.venv/bin/python paper/build.py                           # LaTeX, PDF and Word; needs pandoc and xelatex
```

Edit only `paper/manuscript.md`. The build script overwrites the other copies.

`statsmodels` prints convergence warnings for some models. If a classical model fails to fit, the engine uses the persistence forecast and does not record it. In the saved run this affected the dynamic factor model at five origins.
