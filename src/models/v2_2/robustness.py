"""Checks made after the main run, on the same test period, so they are not new evidence.

They ask whether the paper's comparisons depend on how the graph models are trained, whether a linear
model gains from trade links, and how a simple seasonal forecast compares.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from src.models.results import ROBUSTNESS, Run
from src.models.v2_2.config import CONFIG
from src.models.v2_2.forecasters import (
    SEASONAL,
    Training,
    forecast,
    seasonal_forecast,
    training_origins,
)
from src.models.v2_2.graphs import build
from src.models.v2_2.panel import Panel, load_panel
from src.models.v2_2.run import over_origins, require_complete, task_list

GRAPHS = ("identity_no_trade", "import_share", "uniform")
SETTINGS = {"scaled target": Training(scale_target=True), "100 steps": Training(steps=100), "scaled target, 100 steps": Training(steps=100, scale_target=True)}
LINEAR = [(slopes, lags, energy) for slopes in ("pooled", "country intercepts", "by country") for lags in (1, 2) for energy in (False, True)]


def rows(panel: Panel, h: int, t: int, mean: np.ndarray, **labels) -> pd.DataFrame:
    return pd.DataFrame({**labels, "horizon": h, "forecast_origin": str(panel.quarters[t]), "country": panel.countries,
                         "mean": mean, "actual": panel.cpi[t + h]})


def retrain(job: tuple[str, int]) -> pd.DataFrame:
    """Both graph models under one training setting and seed."""
    setting, seed = job
    panel = load_panel()
    return pd.concat([
        rows(panel, h, t, forecast(model, panel, h, t, seed=seed, variant=graph, training=SETTINGS[setting])[0],
              setting=setting, model=model, graph_variant=graph, seed=str(seed))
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
        frames += [rows(panel, h, t, seasonal_forecast(panel.prices, h, t, version), model="seasonal", setting=version, graph_variant="none", seed="deterministic") for version in SEASONAL]
        for slopes, lags, energy in LINEAR:
            label = f"{slopes.capitalize()}, {lags} lag{'s' * (lags > 1)}{', energy' * energy}"
            frames += [rows(panel, h, t, linear_forecast(panel, h, t, graph, slopes, lags, energy), model="linear", setting=label, graph_variant=graph, seed="deterministic") for graph in GRAPHS]
    return pd.concat(frames, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run, panel = Run(ROBUSTNESS), load_panel()
    simple, jobs = simple_models(panel), [(setting, seed) for seed in CONFIG["seeds"] for setting in SETTINGS]
    per_version = len(task_list(panel)) * len(panel.countries)
    require_complete(simple, per_version * (len(SEASONAL) + len(LINEAR) * len(GRAPHS)))
    graph = pd.concat(over_origins(retrain, jobs, args.workers, run), ignore_index=True)
    require_complete(graph, per_version * len(jobs) * len(CONFIG["models"]["graph"]) * len(GRAPHS))
    run.save({"simple_forecasts": simple, "graph_forecasts": graph}, seeds=CONFIG["seeds"])


if __name__ == "__main__":
    main()
