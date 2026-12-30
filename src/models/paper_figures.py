"""Draw the paper's figures into paper/figures/ from the benchmark results."""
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
    load_panel_table,
)
from src.models.results import BENCHMARK, FORECAST_COLUMNS, load
from src.models.v2_2.config import CONFIG
from src.models.v2_2.evaluate import (
    CONTROL,
    fixed_interval,
    origin_losses,
    split_error,
)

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


def graph_differences(forecasts: pd.DataFrame) -> None:
    """Difference in MAE between each graph and the same network without links, with 95% fixed-smoothing intervals."""
    losses = origin_losses(forecasts[forecasts.model.isin(GRAPH_MODELS)], ["model"])
    graphs = [graph for graph in reversed(CONFIG["graph_variants"]) if graph != CONTROL]
    figure, axes = plt.subplots(2, len(HORIZONS), figsize=(10, 6), sharey=True, sharex="row")
    for row, model in zip(axes, GRAPH_MODELS, strict=True):
        for axis, horizon in zip(row, HORIZONS, strict=True):
            differences = [(losses[(model, horizon, graph)] - losses[(model, horizon, CONTROL)]).to_numpy() for graph in graphs]
            axis.axvline(0, color=GRAY, linewidth=1)
            axis.hlines(graphs, *zip(*map(fixed_interval, differences), strict=True), color=COLORS[model], linewidth=2)
            axis.plot([difference.mean() for difference in differences], graphs, "o", color=COLORS[model], markersize=7, markeredgecolor="white")
            axis.set_title(f"{NAMES[model]}, h = {horizon}", fontsize=10)
            axis.grid(axis="y", visible=False)
    figure.supxlabel("Difference in MAE from the network without links (pp); right of zero is worse", fontsize=10)
    _save(figure, "graph_differences.png")


def gap_over_time(forecasts: pd.DataFrame, panel: pd.DataFrame) -> None:
    """Inflation known at each origin, and what import shares add to the common and the relative error at h = 1."""
    parts = split_error(forecasts[(forecasts.horizon == 1) & forecasts.model.isin(GRAPH_MODELS)])
    average = panel.groupby("quarter").cpi_yoy.mean().shift(1)  # quarter t-1 is the last one known at origin t
    figure, (top, *panels) = plt.subplots(3, 1, figsize=(9, 6.5), sharex=True, height_ratios=(1, 1.3, 1.3))
    for axis, model in zip(panels, GRAPH_MODELS, strict=True):
        for part, label, color, style in zip(parts, ("Common part", "Relative part"), (COLORS[model], INK), ("-", "--"), strict=True):
            loss = origin_losses(part, ["model"])
            gap = loss[(model, 1, "import_share")] - loss[(model, 1, CONTROL)]
            axis.plot(gap.index, gap, style, color=color, linewidth=2, label=label)
        axis.axhline(0, color=GRAY, linewidth=1)
        axis.set_ylabel(f"{NAMES[model]}:\nextra error (pp)")
        axis.legend(frameon=False, loc="upper left")
    top.plot(gap.index, average.loc[gap.index], color=INK, linewidth=2)
    top.set_ylabel("Inflation in t-1 (%)")
    axis.set_xticks(range(0, len(gap), 4), gap.index[::4])
    axis.set_xlabel("Forecast origin")
    _save(figure, "gap_over_time.png")


def main() -> None:
    forecasts = load(BENCHMARK, "forecasts", FORECAST_COLUMNS)
    FIGURES.mkdir(exist_ok=True)
    with plt.rc_context(STYLE):
        graph_differences(forecasts)
        gap_over_time(forecasts, load_panel_table())
    print(f"Wrote 2 figures to {FIGURES}")


if __name__ == "__main__":
    main()
