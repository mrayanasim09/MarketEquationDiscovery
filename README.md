# Do trade networks help graph neural networks forecast EU inflation?

[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.2139%2Fssrn.7009041-blue)](https://doi.org/10.2139/ssrn.7009041)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0005--7280--730X-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0005-7280-730X)

**Rayyan Asim**, Independent Researcher  
[mrayanasim09@gmail.com](mailto:mrayanasim09@gmail.com) · [Earlier working paper on SSRN](https://doi.org/10.2139/ssrn.7009041)

---

This project tests whether trade links help graph neural networks (GNNs) forecast quarterly inflation in the 27 EU countries. Fifteen model versions, from small GNNs to a global VAR, are each run with import shares, with equal weights and without links. The paper is in [paper/manuscript.md](paper/manuscript.md).

What the results show:

- Adding import shares never lowers the error significantly. In 41 of 45 comparisons of model version and horizon, the error is higher than without links.
- The error common to all countries is higher with links in all 45 comparisons. The country-specific part is lower in 35, but equal weights do at least as well in 41 of 45, so this gain does not depend on who trades with whom. None of these differences is significant.
- A seasonal autoregression for each country, without links, has a lower error than every network at every horizon, though not significantly.
- These results do not rule out that inflation spreads along trade links. In simulated panels that follow the actual path of common inflation, a comparison with no links never finds a spillover, even a strong one. In-sample regressions have more power. Their estimates of the spillover are positive but imprecise, and the regressions were chosen or added after seeing these data.

This work replaces an earlier SSRN paper on 23 economies with different data. That paper advised central banks to track the structure of trade networks, and these EU results give no support for that advice. The test period was known when this design was fixed, so the results still need a test on unseen data.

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
│   ├── models/                  # Models, benchmark, evaluation, tables and figures
│   └── retest/                  # Draft test on 1999-2009 data, on hold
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

The result files are attached to the [v2.3.0 release](https://github.com/mrayanasim09/MarketEquationDiscovery/releases/tag/v2.3.0). [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) says where each one goes. With them in place, these commands rebuild the paper's figures and tables, then the LaTeX, PDF and Word copies:

```bash
python -m src.models.paper_figures
python -m src.models.paper_tables
python paper/build.py              # needs pandoc and xelatex
```

Two earlier runs (v2.1 and v2.2) had errors, which [CHANGELOG.md](CHANGELOG.md) lists. The v2.1 engine was removed; its last version is in commit `9deb0a6`. The v2.2 run covered 20 countries and is in the v2.2.0 release.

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
| Added after the main run | `bvar` (Minnesota prior), `gvar` (global VAR), `gcn_tuned`, `temporal_graph_tuned`, `seasonal_gnar` (network autoregression), `gcn_anchored`, `temporal_graph_anchored`, `attention_anchored` |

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

The paper compares mean absolute errors with Diebold-Mariano tests, splits the error into a part common to all countries and a country-specific part, and adds Clark-West tests and simulated panels with a known spillover. See [docs/STATISTICAL_TESTS.md](docs/STATISTICAL_TESTS.md).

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
