# Reading the result files

The files are in `experiments/results/v2_2/`. They are attached to the [v2.2.0 release](https://github.com/mrayanasim09/MarketEquationDiscovery/releases/tag/v2.2.0) and are not in the repo itself. Every parquet file also has the columns `run_id`, `git_commit`, `dataset_version`, `configuration_id` and `execution_timestamp`.

| File | Rows | One row per |
|---|---:|---|
| `forecasts.parquet` | 785,780 | country, origin, horizon, model, graph and seed |
| `calibration_forecasts.parquet` | 132,260 | the same, for the 2015 and 2016 origins that set the interval widths |
| `metrics.parquet` | 9,336 | model, graph, seed, horizon and metric |
| `tests.parquet` | 462 | GNN, graph, horizon and comparator |
| `manifest.json` | | run settings, package versions, interval widths and file hashes |

- **Forecasts:** `mean`, `lower_80`, `upper_80`, `lower_95`, `upper_95`, `actual`, `forecast_origin`, `target_quarter` and `fallback`, which marks persistence forecasts used after a failed fit.
- **Metrics:** `metric` is one of `mae`, `rmse`, `smape`, `crps`, `interval_coverage_80`, `interval_coverage_95`, `interval_width_80` or `interval_width_95`. The number is in `value`.
- **Tests:** see `STATISTICAL_TESTS.md`.

`seed` is `deterministic` for models that run once, and `graph_variant` is `none` for models without a graph.

```python
import pandas as pd

metrics = pd.read_parquet("experiments/results/v2_2/metrics.parquet")
mae = metrics[metrics.metric == "mae"]
print(mae.groupby(["model", "graph_variant", "horizon"])["value"].mean().unstack())
```
