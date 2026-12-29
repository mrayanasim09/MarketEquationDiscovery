"""Checks made after the main run, on the same test period, so they are not new evidence.

They ask whether the paper's comparisons depend on how the graph models are trained, whether a linear
model gains from trade links, and how a simple seasonal forecast compares.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch

from src.config import ROOT
from src.models.v2_2.config import CONFIG
from src.models.v2_2.forecasters import (
    SEASONAL,
    forecast,
    seasonal_forecast,
    training_origins,
)
from src.models.v2_2.graphs import build
from src.models.v2_2.panel import Panel, load_panel
from src.models.v2_2.run import task_list

FOLDER = ROOT / "experiments/results/v2_3_robustness"
GRAPHS = ("identity_no_trade", "import_share", "uniform")
SETTINGS = {"scaled target": (True, 30), "100 steps": (False, 100), "scaled target, 100 steps": (True, 100)}
LINEAR = [(slopes, lags, energy) for slopes in ("pooled", "country intercepts", "by country") for lags in (1, 2) for energy in (False, True)]


def _rows(panel: Panel, h: int, t: int, mean: np.ndarray, **labels) -> pd.DataFrame:
    return pd.DataFrame({**labels, "horizon": h, "forecast_origin": str(panel.quarters[t]), "country": panel.countries,
                         "mean": mean, "actual": panel.cpi[t + h]})


def retrain(job: tuple[str, int]) -> pd.DataFrame:
    """Both graph models under one training setting and seed."""
    setting, seed = job
    torch.set_num_threads(1)
    panel, (scale, steps) = load_panel(), SETTINGS[setting]
    return pd.concat([
        _rows(panel, h, t, forecast(model, panel, h, t, seed=seed, variant=graph, scale_target=scale, steps=steps)[0],
              setting=setting, model=model, graph_variant=graph, seed=seed)
        for h, t in task_list(panel) for model in CONFIG["models"]["graph"] for graph in GRAPHS
    ])


def linear_forecast(panel: Panel, h: int, t: int, graph: str, slopes: str, lags: int, energy: bool) -> np.ndarray:
    """Least squares on own lags, plus the graph's average of the same variables in other countries."""
    def inputs(s: int) -> np.ndarray:
        columns = [series[s - lag] for lag in range(1, lags + 1) for series in ([panel.cpi, panel.energy] if energy else [panel.cpi])]
        if graph != "identity_no_trade":
            weights = {lag: build(panel.trade[s - lag], graph, np.random.default_rng(0)) for lag in range(1, lags + 1)}
            columns += [weights[lag] @ series[s - lag] for lag in weights for series in ([panel.cpi, panel.energy] if energy else [panel.cpi])]
        return np.stack(columns, axis=1)

    origins = training_origins(panel, h, t)
    x, y, new = np.stack([inputs(s) for s in origins]), panel.cpi[[s + h for s in origins]], inputs(t)
    axis = (0, 1) if slopes == "pooled" else 0
    mean_x, mean_y = x.mean(axis=axis), y.mean(axis=axis)
    x, y, new = x - mean_x, y - mean_y, new - mean_x
    if slopes == "by country":
        beta = np.stack([np.linalg.lstsq(x[:, i], y[:, i], rcond=None)[0] for i in range(x.shape[1])])
        return mean_y + (new * beta).sum(axis=1)
    return mean_y + new @ np.linalg.lstsq(x.reshape(-1, x.shape[-1]), y.ravel(), rcond=None)[0]


def simple_models(panel: Panel) -> pd.DataFrame:
    frames = []
    for h, t in task_list(panel):
        frames += [_rows(panel, h, t, seasonal_forecast(panel.prices, h, t, version), model="seasonal", setting=version, graph_variant="none") for version in SEASONAL]
        for slopes, lags, energy in LINEAR:
            label = f"{slopes.capitalize()}, {lags} lag{'s' * (lags > 1)}{', energy' * energy}"
            frames += [_rows(panel, h, t, linear_forecast(panel, h, t, graph, slopes, lags, energy), model="linear", setting=label, graph_variant=graph) for graph in GRAPHS]
    return pd.concat(frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    FOLDER.mkdir(parents=True, exist_ok=True)
    simple, graph = FOLDER / "simple_forecasts.parquet", FOLDER / "graph_forecasts.parquet"
    if not simple.exists():
        simple_models(load_panel()).to_parquet(simple, index=False)
    if not graph.exists():
        with ProcessPoolExecutor(args.workers) as pool:
            pd.concat(pool.map(retrain, [(setting, seed) for seed in CONFIG["seeds"] for setting in SETTINGS])).to_parquet(graph, index=False)


if __name__ == "__main__":
    main()
