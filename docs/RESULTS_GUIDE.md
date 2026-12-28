# Reading the result files

The files are in `experiments/results/v2_1/`. They hold the v2.1 results that the paper reports, and are not in the repo because of their size. Every file also has the columns `run_id`, `git_commit`, `dataset_version`, `configuration_id` and `execution_timestamp`.

| File | Rows | One row per |
|---|---:|---|
| `forecasts.parquet` | 783,760 | country, origin, horizon, model, graph and seed |
| `metrics.parquet` | 9,312 | model, graph, seed, horizon and metric |
| `dm_tests.parquet` | 6,720 | GNN, graph, seed, horizon and comparator |

- **Forecasts:** `mean`, `lower_80`, `upper_80`, `lower_95`, `upper_95`, `actual`, `forecast_origin` and `target_quarter`.
- **Metrics:** `metric` is one of `mae`, `rmse`, `smape`, `crps`, `interval_coverage_80`, `interval_coverage_95`, `interval_width_80` or `interval_width_95`. The number is in `value`.
- **Tests:** see `STATISTICAL_TESTS.md`.

`seed` is `deterministic` for models that run once, and `graph_variant` is `none` for models without a graph.

```python
import pandas as pd

metrics = pd.read_parquet("experiments/results/v2_1/metrics.parquet")
mae = metrics[metrics.metric == "mae"]
print(mae.groupby(["model", "graph_variant", "horizon"])["value"].mean().unstack())
```
