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

Put the files from the release in these folders. Files with a prefix lose it.

| Folder in `experiments/results/` | Files in the release | Made by | Time |
|---|---|---|---|
| `v2_3/` | `forecasts`, `calibration_forecasts`, `metrics`, `tests` | `src.models.v2_2.run` | under an hour |
| `v2_3_robustness/` | `graph_forecasts`, `simple_forecasts` | `src.models.v2_2.robustness` | under an hour |
| `v2_3_extensions/` | `extension_forecasts`, `extension_tests` | `src.models.v2_2.extensions` | under an hour |
| `v2_3_followup/` | `followup_forecasts` | `src.models.v2_2.followup` | about 20 minutes |
| `v2_3_simulation/` | `simulation` | `src.models.v2_2.followup --simulate` | two to three hours |
| `v2_3_power/` | `power_estimates`, `power_monthly`, `power_forecasts`, `power_tests`, `power_energy` | `src.models.v2_2.power` | a few minutes |

To make a folder yourself, run the module in the third column with `.venv/bin/python -m`. Then rebuild the paper:

```bash
.venv/bin/python -m src.models.paper_figures   # paper/figures/
.venv/bin/python -m src.models.paper_tables    # tables in paper/manuscript.md
.venv/bin/python -m src.models.paper_facts     # prints the numbers quoted in the text
.venv/bin/python paper/build.py                # LaTeX, PDF and Word; needs pandoc and xelatex
```

Edit only `paper/manuscript.md`. The build script overwrites the other copies.
