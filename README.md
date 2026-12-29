# Do trade networks help graph neural networks forecast EU inflation?

[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.2139%2Fssrn.7009041-blue)](https://doi.org/10.2139/ssrn.7009041)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0005--7280--730X-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0005-7280-730X)

**Rayyan Asim**, Independent Researcher  
[mrayanasim09@gmail.com](mailto:mrayanasim09@gmail.com) · [Earlier working paper on SSRN](https://doi.org/10.2139/ssrn.7009041)

---

This benchmark tests whether trade links help two graph neural networks (GNNs) forecast quarterly inflation in the 27 EU countries, one, two and four quarters ahead. Each GNN is compared with the same network without links, with equal weights, and with other forecasting models. The paper is in [paper/manuscript.md](paper/manuscript.md).

What the results show:

- No trade graph lowers the error of either GNN at any horizon, compared with the same network without links. The differences are 0.41 to 0.66 percentage points for the GCN and 0.02 to 0.14 for the Temporal Graph model, and none is statistically significant.
- Trade weights beat equal weights significantly in 3 of 30 comparisons, by about 1% of the error. The gain disappears when the network is trained with other settings.
- A seasonal mean has the lowest error at every horizon. Neither GNN differs significantly from ARIMA, a dynamic factor model or a constant 2% forecast.

The SSRN entry is an earlier paper on 23 economies with different data. It advised central banks to track the structure of trade networks, and these EU results give no support for that advice. The test period was known when this design was fixed, so the results still need a test on unseen data.

---

## Repository structure

```
.
├── data/raw/v2/                 # Eurostat HICP and Comext data
├── data/processed/v2/           # Quarterly panel and trade matrices
├── docs/                        # Guides and research protocols
├── experiments/results/         # Result files (v2_3, not in the repo) and records of the old v2.1 run
├── paper/
│   ├── manuscript.md            # The paper; edit only this copy
│   ├── figures/                 # Drawn by src/models/paper_figures.py
│   └── build.py                 # Builds the LaTeX, PDF and Word copies
├── src/
│   ├── acquisition/             # Downloads
│   ├── ingestion/               # Parsing
│   ├── transform/               # Quarterly features and trade matrices
│   └── models/                  # Models, benchmark, evaluation, tables and figures
├── tests/
├── reproduce.sh                 # Full run on macOS and Linux
└── reproduce.ps1                # Full run on Windows
```

---

## Installation

```bash
git clone https://github.com/mrayanasim09/MarketEquationDiscovery
cd MarketEquationDiscovery
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Running the benchmark

Run the benchmark (v2.3) that the paper reports. It needs Python 3.12 or newer, takes under an hour on an Apple Silicon laptop, and writes to `experiments/results/v2_3/`:

```bash
./reproduce.sh
```

The result files (44 MB) are attached to the [v2.3.0 release](https://github.com/mrayanasim09/MarketEquationDiscovery/releases/tag/v2.3.0). With the main files in `experiments/results/v2_3/`, `graph_forecasts.parquet` and `simple_forecasts.parquet` in `experiments/results/v2_3_robustness/`, and the extension files in `experiments/results/v2_3_extensions/`, these commands rebuild the paper's figures and tables, then the LaTeX, PDF and Word copies:

```bash
python -m src.models.v2_2.robustness  # only without the robustness files; under an hour
python -m src.models.v2_2.extensions  # only without the extension files; under an hour
python -m src.models.paper_figures
python -m src.models.paper_tables
python paper/build.py              # needs pandoc and xelatex
```

Two earlier runs (v2.1 and v2.2) had errors, which the paper's appendix lists. The v2.1 engine was removed; its last version is in commit `9deb0a6`. The v2.2 run covered 20 countries and is in the v2.2.0 release.

---

## Benchmark design

| Property | Value |
|---|---|
| Target variable | Quarterly CPI inflation, YoY (%) |
| Countries | All 27 EU countries (AUT, BEL, BGR, CYP, CZE, DEU, DNK, ESP, EST, FIN, FRA, GRC, HRV, HUN, IRL, ITA, LTU, LUX, LVA, MLT, NLD, POL, PRT, ROU, SVK, SVN, SWE) |
| First training origin | 2012Q1 |
| Calibration origins (interval widths) | 2015Q1 – 2016Q4 |
| Test origins | 2017Q1 – 2025Q3 (expanding window) |
| Forecast horizons | h = 1, 2, 4 quarters ahead |
| Neural seeds | 20 (seeds 42 – 61) |
| Model, graph, seed, horizon and origin combinations | 39,390 |
| Total forecast rows | 1,063,530 |

---

## Models

| Category | Model |
|---|---|
| Classical | `constant`, `seasonal`, `persistence`, `arima`, `var`, `shrinkage_var`, `ets`, `dynamic_factor` |
| Machine learning | `ridge`, `gradient_boosting` |
| Deep learning (non-graph) | `mlp`, `lstm`, `tcn` |
| Graph neural networks | `gcn`, `temporal_graph` |

---

## Graphs

Row `i` of a graph holds the weights that country `i` places on the others.

| Graph | Weight that country i places on country j |
|---|---|
| `import_share` | Imports of i from j |
| `export_share` | Exports from i to j |
| `undirected` | Imports plus exports between i and j |
| `log_trade` | Log of one plus imports of i from j |
| `top_k_incoming` | Imports of i from j, if j is among the five largest suppliers of i |
| `degree_preserving_random` | Import values shuffled among existing links |
| `uniform` | The same weight for every other country |
| `identity_no_trade` | None; each country uses only its own inputs |

---

## Evaluation

Errors are measured with MAE, RMSE, sMAPE and CRPS, plus the coverage and width of 80% and 95% prediction intervals. Each GNN is tested against the same network without links, against equal weights, and against nine other models, with a corrected Diebold-Mariano test. See [docs/STATISTICAL_TESTS.md](docs/STATISTICAL_TESTS.md).

---

## Data sources

| Source | Data |
|---|---|
| [Eurostat Comext](https://ec.europa.eu/eurostat/web/international-trade-in-goods/data/database) | Monthly bilateral goods exports |
| [Eurostat HICP](https://ec.europa.eu/eurostat/web/hicp) | Monthly consumer price and energy indices |

Both sources are public.

---

## Documentation

| Document | Description |
|---|---|
| [docs/OVERVIEW.md](docs/OVERVIEW.md) | Questions and main results |
| [docs/BENCHMARK_PROTOCOL.md](docs/BENCHMARK_PROTOCOL.md) | Summary of the protocol |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | How to rerun the benchmark and rebuild the paper |
| [docs/RESULTS_GUIDE.md](docs/RESULTS_GUIDE.md) | Columns of the result files |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Code layout |
| [docs/DATA_DESCRIPTION.md](docs/DATA_DESCRIPTION.md) | The data files |
| [docs/GRAPH_MODELS.md](docs/GRAPH_MODELS.md) | The two graph models and the eight graphs |
| [docs/STATISTICAL_TESTS.md](docs/STATISTICAL_TESTS.md) | The tests and how to read them |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | Limitations |
| [docs/FAQ.md](docs/FAQ.md) | Frequently asked questions |

---

## Citation

The SSRN entry is an earlier and different paper from this project.

```bibtex
@article{asim2026predicting,
  title   = {Predicting Inflation Contagion: A Spatio-Temporal Graph Neural
             Network Approach to Global Trade},
  author  = {Asim, Rayyan},
  journal = {Preprint / Working Paper},
  year    = {2026},
  doi     = {10.2139/ssrn.7009041},
  url     = {https://doi.org/10.2139/ssrn.7009041}
}
```

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).

## Acknowledgements

Data provided by Eurostat. This research received no external funding.
