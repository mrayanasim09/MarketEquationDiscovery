# Reading the result files

The files are in `experiments/results/v2_3/`. They are attached to the [v2.3.0 release](https://github.com/mrayanasim09/MarketEquationDiscovery/releases/tag/v2.3.0) and are not in the repo itself. Every parquet file also has the columns `run_id`, `git_commit`, `dataset_version`, `configuration_id` and `execution_timestamp`.

| File | Rows | One row per |
|---|---:|---|
| `forecasts.parquet` | 1,063,530 | country, origin, horizon, model, graph and seed |
| `calibration_forecasts.parquet` | 179,010 | the same, for the 2015 and 2016 origins that set the interval widths |
| `metrics.parquet` | 9,360 | model, graph, seed, horizon and metric |
| `tests.parquet` | 510 | GNN, graph, horizon and comparator |
| `manifest.json` | | run settings, package versions, interval widths and file hashes |

`experiments/results/v2_3_robustness/` holds the extra checks: `graph_forecasts.parquet` (981,720 rows, retrained networks) and `simple_forecasts.parquet` (106,353 rows, linear and seasonal models). Their `setting` column names the version.

`experiments/results/v2_3_extensions/` holds the Minnesota BVAR (`bvar`), the global VAR (`gvar`) and the tuned networks (`gcn_tuned`, `temporal_graph_tuned`): `forecasts.parquet` (338,148 rows), whose `setting` column gives the settings chosen at that origin, and `tests.parquet` (114 rows).

`experiments/results/v2_3_followup/` holds the seasonal network autoregression (`seasonal_gnar`) and the anchored networks: `forecasts.parquet` (499,041 rows), whose `setting` column gives the number of training steps.

`experiments/results/v2_3_simulation/` holds `simulation.parquet`: the MAE of each model at each origin of each simulated panel. `spillover` and `shock` name the design.

`experiments/results/v2_3_power/` holds `tests.parquet` (13,200 rows: whether each test found the spillover in each simulated panel, by own lag), `estimates.parquet` (the quarterly regression on the actual panel), `monthly.parquet` (the monthly one), `forecasts.parquet` (the autoregression with the EU average, `average_ar`) and `energy.parquet` (the GCN on surge panels with two kinds of energy inflation).

- **Forecasts:** `mean`, `lower_80`, `upper_80`, `lower_95`, `upper_95`, `actual`, `forecast_origin`, `target_quarter` and `fallback`, which marks persistence forecasts used after a failed fit.
- **Metrics:** `metric` is one of `mae`, `rmse`, `smape`, `crps`, `interval_coverage_80`, `interval_coverage_95`, `interval_width_80` or `interval_width_95`. The number is in `value`.
- **Tests:** see `STATISTICAL_TESTS.md`.

`seed` is `deterministic` for models that run once, and `graph_variant` is `none` for models without a graph.

```python
import pandas as pd

metrics = pd.read_parquet("experiments/results/v2_3/metrics.parquet")
mae = metrics[metrics.metric == "mae"]
print(mae.groupby(["model", "graph_variant", "horizon"])["value"].mean().unstack())
```
