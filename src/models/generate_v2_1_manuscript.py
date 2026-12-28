"""Draw the paper's figures into experiments/results/v2_1/manuscript/. Tables come from paper_tables.py."""
from __future__ import annotations

import sys
from pathlib import Path

# Use Agg backend for matplotlib to prevent GUI errors in headless environment
import matplotlib
import pandas as pd

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT))

from src.models.paper_tables import CONTROL, GRAPH_MODELS, NAMES  # noqa: E402
from src.models.storage_v2_1 import RESULTS  # noqa: E402


def main() -> int:
    print("Starting manuscript artifact generation...")
    manuscript_dir = RESULTS / "manuscript"
    manuscript_dir.mkdir(parents=True, exist_ok=True)

    # Load required data
    forecasts_path = RESULTS / "forecasts.parquet"
    metrics_path = RESULTS / "metrics.parquet"

    # Make sure we have the required results files
    if not (forecasts_path.exists() and metrics_path.exists()):
        print("Error: Missing result files (forecasts and metrics parquet files). Execute benchmark first.")
        return 1

    forecasts = pd.read_parquet(forecasts_path)
    metrics = pd.read_parquet(metrics_path)

    # ====================================================
    # FIGURES GENERATION
    # ====================================================
    print("Generating Figures...")

    # 1. Forecast comparison time series
    # Plot forecast vs actual for FRA and DEU at H1 for a specific seed
    plt.figure(figsize=(12, 6))
    sns.set_theme(style="whitegrid")

    seed_42_df = forecasts[(forecasts.seed == "42") & (forecasts.horizon == 1) & (forecasts.country.isin(["FRA", "DEU"]))]
    if not seed_42_df.empty:
        # Get best graph model (e.g. temporal_graph with directed_trade) and arima baseline
        graph_f = seed_42_df[(seed_42_df.model == "temporal_graph") & (seed_42_df.graph_variant == "directed_trade")]
        arima_f = seed_42_df[(seed_42_df.model == "arima")]

        # Sort values by target_quarter
        graph_f = graph_f.sort_values("target_quarter")
        arima_f = arima_f.sort_values("target_quarter")

        # Plot for FRA
        fra_graph = graph_f[graph_f.country == "FRA"]
        fra_arima = arima_f[arima_f.country == "FRA"]

        plt.plot(fra_graph.target_quarter, fra_graph.actual, label="Actual FRA", color="black", linewidth=2)
        plt.plot(fra_graph.target_quarter, fra_graph["mean"], label="Temporal Graph (directed_trade) FRA", color="blue", linestyle="--")
        plt.plot(fra_arima.target_quarter, fra_arima["mean"], label="ARIMA FRA", color="red", linestyle=":")

        plt.xlabel("Quarter", fontsize=12)
        plt.ylabel("CPI YoY Inflation (%)", fontsize=12)
        plt.xticks(rotation=45)
        plt.legend()
        plt.tight_layout()
        plt.savefig(manuscript_dir / "forecast_comparison.png", dpi=300)
        plt.close()
        print("forecast_comparison.png generated.")

    # Graph models enter the model comparisons with the no-trade graph, as in the paper's tables.
    def comparable(frame: pd.DataFrame) -> pd.DataFrame:
        kept = frame[~frame.model.isin(GRAPH_MODELS) | (frame.graph_variant == CONTROL)]
        return kept.assign(model=kept.model.map(NAMES))

    # 2. Error distribution (box plot)
    plt.figure(figsize=(12, 6))
    forecasts_err = comparable(forecasts[forecasts.horizon == 1])
    forecasts_err["error"] = forecasts_err.actual - forecasts_err["mean"]
    sns.boxplot(data=forecasts_err, x="model", y="error", color="#8fb3d9", fliersize=2)
    plt.xlabel("")
    plt.ylabel("Error at h = 1 (actual minus forecast, pp)", fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(manuscript_dir / "error_distribution.png", dpi=300)
    plt.close()
    print("error_distribution.png generated.")

    # 3. Prediction interval coverage plots
    plt.figure(figsize=(10, 6))
    cov_df = comparable(metrics[metrics.metric.isin(["interval_coverage_80", "interval_coverage_95"])])
    cov_df["metric"] = cov_df.metric.map({"interval_coverage_80": "80% interval", "interval_coverage_95": "95% interval"})
    sns.barplot(data=cov_df, x="model", y="value", hue="metric", palette="muted", errorbar=None)
    plt.axhline(0.80, color="blue", linestyle="--", alpha=0.5, label="80% Nominal")
    plt.axhline(0.95, color="red", linestyle="--", alpha=0.5, label="95% Nominal")
    plt.xlabel("")
    plt.ylabel("Coverage Fraction", fontsize=12)
    plt.xticks(rotation=45)
    plt.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4)
    plt.tight_layout()
    plt.savefig(manuscript_dir / "prediction_interval_coverage.png", dpi=300)
    plt.close()
    print("prediction_interval_coverage.png generated.")

    # 4. Graph variant performance heatmap (MAE)
    plt.figure(figsize=(10, 6))
    graph_mae = metrics[(metrics.model.isin(["gcn", "temporal_graph"])) & (metrics.metric == "mae")]
    if not graph_mae.empty:
        pivot_mae = graph_mae.pivot_table(index="graph_variant", columns="horizon", values="value", aggfunc="mean")
        sns.heatmap(pivot_mae, annot=True, fmt=".3f", cmap="YlOrRd")
        plt.xlabel("Horizon (Quarters)", fontsize=12)
        plt.ylabel("Graph Variant", fontsize=12)
        plt.tight_layout()
        plt.savefig(manuscript_dir / "graph_variant_heatmap.png", dpi=300)
        plt.close()
        print("graph_variant_heatmap.png generated.")

    # 5. MAE by model, one panel per horizon; bars mark the seed mean, lines the seed range
    mae_df = comparable(metrics[metrics.metric == "mae"])
    figure, axes = plt.subplots(1, 3, figsize=(13, 5))
    for axis, horizon in zip(axes, (1, 2, 4), strict=True):
        panel = mae_df[mae_df.horizon == horizon]
        order = panel.groupby("model").value.mean().sort_values().index
        sns.barplot(data=panel, x="value", y="model", order=order, color="#4c72b0", errorbar=("pi", 100), ax=axis)
        axis.set(title=f"h = {horizon}", xlabel="MAE (pp)", ylabel="")
    figure.tight_layout()
    figure.savefig(manuscript_dir / "performance_by_horizon.png", dpi=300)
    plt.close(figure)
    print("performance_by_horizon.png generated.")

    print("Figures generated.")
    return 0

if __name__ == "__main__":
    sys.exit(main())
