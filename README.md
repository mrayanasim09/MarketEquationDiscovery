# Do trade networks help graph neural networks forecast EU inflation?

[![Python 3.14](https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e)](LICENSE)
[![DOI](https://img.shields.io/badge/DOI-10.2139%2Fssrn.7009041-blue)](https://doi.org/10.2139/ssrn.7009041)
[![ORCID](https://img.shields.io/badge/ORCID-0009--0005--7280--730X-A6CE39?logo=orcid&logoColor=white)](https://orcid.org/0009-0005-7280-730X)

**Rayyan Asim**, Independent Researcher  
[mrayanasim09@gmail.com](mailto:mrayanasim09@gmail.com) · [Earlier working paper on SSRN](https://doi.org/10.2139/ssrn.7009041)

---

This benchmark compares 13 model families for forecasting quarterly inflation in 20 EU countries, one, two and four quarters ahead. Two graph neural networks (GNNs) are each run on seven trade-based graphs and on an identity graph with no trade links. The paper is in [paper/manuscript.md](paper/manuscript.md).

> **Status, December 2026:** the saved results contain a coding error. In six of the seven trade graphs, a country's own inflation history has almost no weight. The code is fixed, but the benchmark has not been rerun, so these results do not show whether trade links help. [docs/research_protocol_v2_2.md](docs/research_protocol_v2_2.md) describes the corrected benchmark that will replace them.

What the saved results show:

- No GNN beats ARIMA significantly in any of 20 seeds.
- The identity graph has the lowest error at every horizon, averaged over the two GNNs. The one trade graph that kept each country's own history is within 0.05 percentage points of it.
- At four quarters, a constant 2% forecast has a lower error than every model.

---

## Repository structure

```
.
├── data/raw/v2/                 # Eurostat HICP and Comext data
├── data/processed/v2/           # Quarterly panel, trade matrices, forecast samples
├── docs/                        # Guides and research protocols
├── experiments/results/v2_1/    # Configuration, tuning record, results and figures
├── paper/
│   ├── manuscript.md            # The paper; edit only this copy
│   └── build.py                 # Builds the LaTeX, PDF and Word copies
├── src/
│   ├── acquisition/             # Downloads
│   ├── ingestion/               # Parsing (cannot run at present, see docs/ARCHITECTURE.md)
│   ├── transform/               # Quarterly features and trade matrices
│   └── models/                  # Models, benchmark, evaluation, tables and figures
├── tests/
├── reproduce.sh                 # Full run on macOS and Linux
└── reproduce.ps1                # Full run on Windows
```

---

## Installation

### Option A: pip (recommended)

```bash
git clone https://github.com/mrayanasim09/MarketEquationDiscovery
cd MarketEquationDiscovery
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Option B: Conda

```bash
conda env create -f environment.yml
conda activate inflation-gnn
```

---

## Running the benchmark

Check the configuration (a few seconds):

```bash
python -m src.models.validate_v2_1_contract
```

Run everything. The last recorded run took 19.6 hours on an Apple Silicon laptop, without a GPU:

```bash
./reproduce.sh
```

The result files are too large for the repo, so the next commands need a completed run. They rebuild the analysis, the figures, the paper's tables and the paper itself:

```bash
python -m src.models.analyze_v2_1_results
python -m src.models.generate_v2_1_manuscript
python -m src.models.paper_tables
python paper/build.py
```

A new run will not reproduce the GNN results in the paper, because the graph code was corrected after the saved run.

The corrected benchmark (v2.2) runs separately and writes to `experiments/results/v2_2/`:

```bash
python -m src.models.v2_2.run
```

---

## Benchmark design

| Property | Value |
|---|---|
| Target variable | Quarterly CPI inflation, YoY (%) |
| Countries | 20 EU countries (AUT, BEL, BGR, CYP, CZE, DEU, DNK, EST, FIN, FRA, GRC, HRV, HUN, IRL, ITA, LTU, LUX, LVA, MLT, NLD) |
| Training origins | 2011Q2 – 2014Q4 |
| Validation origins | 2015Q1 – 2016Q4 |
| Test origins | 2017Q1 – 2025Q3 (expanding window) |
| Forecast horizons | h = 1, 2, 4 quarters ahead |
| Neural seeds | 20 (seeds 42 – 61) |
| Model, graph, seed, horizon and origin combinations | 39,188 |
| Total forecast rows | 783,760 |

---

## Models

| Category | Model |
|---|---|
| Classical | `persistence`, `arima`, `var`, `bvar` (ridge-shrinkage VAR), `ets`, `dynamic_factor` |
| Machine learning | `ridge`, `gradient_boosting` |
| Deep learning (non-graph) | `mlp`, `lstm`, `tcn` |
| Graph neural networks | `gcn`, `temporal_graph` |

---

## Graphs

Row `i` of a graph holds the weights that country `i` places on the others.

| Graph | Weight that country i places on country j |
|---|---|
| `directed_trade` | Exports from i to j |
| `log_trade` | Log of one plus exports from i to j |
| `import_dependence` | Exports from i to j, divided by total imports of j |
| `top_k_incoming` | Exports from i to j, if i is among the five largest suppliers of j |
| `reversed` | Imports of i from j |
| `undirected` | Exports plus imports between i and j |
| `degree_preserving_random` | Export values shuffled among existing links |
| `identity_no_trade` | None; each country uses only its own inputs |

---

## Evaluation

Errors are measured with MAE, RMSE, sMAPE and CRPS, plus the coverage and width of 80% and 95% prediction intervals. Each GNN is tested against seven other models with a corrected Diebold-Mariano test. See [docs/STATISTICAL_TESTS.md](docs/STATISTICAL_TESTS.md).

---

## Data sources

| Source | Data |
|---|---|
| [Eurostat Comext](https://ec.europa.eu/eurostat/web/international-trade-in-goods/data/database) | Monthly bilateral goods exports |
| [Eurostat HICP](https://ec.europa.eu/eurostat/web/hicp) | Monthly consumer price and energy indices |

All data are from public sources; no proprietary datasets were used.

---

## Documentation

| Document | Description |
|---|---|
| [docs/OVERVIEW.md](docs/OVERVIEW.md) | Project overview and motivation |
| [docs/BENCHMARK_PROTOCOL.md](docs/BENCHMARK_PROTOCOL.md) | Full benchmark protocol specification |
| [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) | Step-by-step reproduction guide |
| [docs/RESULTS_GUIDE.md](docs/RESULTS_GUIDE.md) | Interpreting parquet output schemas |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | Code architecture and data pipeline |
| [docs/DATA_DESCRIPTION.md](docs/DATA_DESCRIPTION.md) | Dataset documentation |
| [docs/GRAPH_MODELS.md](docs/GRAPH_MODELS.md) | GCN and temporal-graph architecture details |
| [docs/STATISTICAL_TESTS.md](docs/STATISTICAL_TESTS.md) | Statistical testing methodology |
| [docs/LIMITATIONS.md](docs/LIMITATIONS.md) | Known limitations and scope |
| [docs/FAQ.md](docs/FAQ.md) | Frequently asked questions |

---

## Citation

The SSRN entry is an earlier and different paper from this project.

```bibtex
@article{asim2026predicting,
  title   = {Predicting Inflation Contagion: A Spatio-Temporal Graph Neural
             Network Approach to Trade-Linked Economies},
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
