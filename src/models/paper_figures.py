"""Draw the paper's figures into paper/figures/ from the v2.2 results."""
from __future__ import annotations

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import ROOT
from src.models.paper_tables import (
    GRAPH_MODELS,
    HORIZONS,
    NAMES,
    interval,
    load_panel_table,
    with_no_trade_graph,
)
from src.models.v2_2.config import CONFIG, RESULTS
from src.models.v2_2.evaluate import CONTROL

FIGURES = ROOT / "paper/figures"
COLORS = {"gcn": "#257de0", "temporal_graph": "#f47230"}
GRAY, INK = "#8a8a8a", "#191919"
STYLE = {
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#c8c8c8", "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True, "grid.color": "#ececec", "savefig.dpi": 200,
}


def _save(figure: plt.Figure, name: str) -> None:
    figure.tight_layout()
    figure.savefig(FIGURES / name)
    plt.close(figure)


def graph_differences(tests: pd.DataFrame) -> None:
    """Difference in MAE between each graph and the no-trade graph, with 95% intervals from the test's standard error."""
    primary = tests[(tests.family == "primary") & (tests.comparator == CONTROL)].set_index(["model", "horizon", "graph_variant"]).sort_index()
    graphs = [graph for graph in reversed(CONFIG["graph_variants"]) if graph != CONTROL]
    figure, axes = plt.subplots(2, len(HORIZONS), figsize=(10, 6), sharey=True, sharex="row")
    for row, model in zip(axes, GRAPH_MODELS, strict=True):
        for axis, horizon in zip(row, HORIZONS, strict=True):
            part = primary.loc[(model, horizon)].loc[graphs]
            axis.axvline(0, color=GRAY, linewidth=1)
            axis.hlines(graphs, *interval(part), color=COLORS[model], linewidth=2)
            axis.plot(part.loss_difference, graphs, "o", color=COLORS[model], markersize=7, markeredgecolor="white")
            axis.set_title(f"{NAMES[model]}, h = {horizon}", fontsize=10)
            axis.grid(axis="y", visible=False)
    figure.supxlabel("Difference in MAE from the no-trade graph (pp); right of zero is worse", fontsize=10)
    _save(figure, "graph_differences.png")


def gap_over_time(forecasts: pd.DataFrame, panel: pd.DataFrame) -> None:
    """Inflation known at each origin, and the import-share graph's extra error at h = 1."""
    part = forecasts[(forecasts.horizon == 1) & forecasts.model.isin(GRAPH_MODELS)]
    loss = (part["mean"] - part.actual).abs().groupby([part.model, part.graph_variant, part.forecast_origin]).mean()
    average = panel.groupby("quarter").cpi_yoy.mean().shift(1)  # quarter t-1 is the last one known at origin t
    figure, (top, bottom) = plt.subplots(2, 1, figsize=(9, 5.5), sharex=True, height_ratios=(1, 1.6))
    for model in GRAPH_MODELS:
        gap = loss[(model, "import_share")] - loss[(model, CONTROL)]
        bottom.plot(gap.index, gap, color=COLORS[model], linewidth=2, label=NAMES[model])
    top.plot(gap.index, average.loc[gap.index], color=INK, linewidth=2)
    top.set_ylabel("Inflation in t-1 (%)")
    bottom.axhline(0, color=GRAY, linewidth=1)
    bottom.set_ylabel("Extra error of\nimport_share (pp)")
    bottom.legend(frameon=False, loc="upper left")
    bottom.set_xticks(range(0, len(gap), 4), gap.index[::4])
    bottom.set_xlabel("Forecast origin")
    _save(figure, "gap_over_time.png")


def model_errors(metrics: pd.DataFrame) -> None:
    """MAE by model; lines show the range over seeds."""
    mae = with_no_trade_graph(metrics[metrics.metric == "mae"])
    figure, axes = plt.subplots(1, len(HORIZONS), figsize=(11, 4.6))
    for axis, horizon in zip(axes, HORIZONS, strict=True):
        part = mae[mae.horizon == horizon].groupby("model").value.agg(["mean", "min", "max"]).sort_values("mean", ascending=False)
        labels, colors = [NAMES[model] for model in part.index], [COLORS.get(model, GRAY) for model in part.index]
        axis.hlines(labels, part["min"], part["max"], color=colors, linewidth=2)
        axis.scatter(part["mean"], labels, color=colors, s=45, edgecolor="white", zorder=3)
        axis.set(title=f"h = {horizon}", xlabel="MAE (pp)", xlim=(0, None))
        axis.grid(axis="y", visible=False)
    _save(figure, "model_errors.png")


def interval_coverage(metrics: pd.DataFrame) -> None:
    """Coverage of the 80% and 95% intervals, averaged over horizons."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
    order = None
    for axis, level in zip(axes, (80, 95), strict=True):
        part = with_no_trade_graph(metrics[metrics.metric == f"interval_coverage_{level}"]).groupby("model").value.mean()
        order = part.sort_values().index if order is None else order
        part = part.loc[order]
        axis.axvline(level / 100, color=INK, linewidth=1, linestyle="--")
        axis.scatter(part, [NAMES[model] for model in order], color=[COLORS.get(model, GRAY) for model in order], s=45, zorder=3)
        axis.set(title=f"{level}% interval", xlabel="Share of outcomes inside", xlim=(0, 1))
        axis.grid(axis="y", visible=False)
    _save(figure, "interval_coverage.png")


def main() -> None:
    forecasts = pd.read_parquet(RESULTS / "forecasts.parquet", columns=["model", "graph_variant", "horizon", "forecast_origin", "mean", "actual"])
    metrics, tests = pd.read_parquet(RESULTS / "metrics.parquet"), pd.read_parquet(RESULTS / "tests.parquet")
    FIGURES.mkdir(exist_ok=True)
    with plt.rc_context(STYLE):
        graph_differences(tests)
        gap_over_time(forecasts, load_panel_table())
        model_errors(metrics)
        interval_coverage(metrics)
    print(f"Wrote 4 figures to {FIGURES}")


if __name__ == "__main__":
    main()
