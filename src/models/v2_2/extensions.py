"""Minnesota BVAR, global VAR and tuned graph networks: python -m src.models.v2_2.extensions

The design is docs/research_protocol_v2_3_extensions.md. The v2.3 results are read, never changed.
"""
from __future__ import annotations

import argparse
import itertools
from collections.abc import Iterator
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.results import BENCHMARK, EXTENSIONS, FORECAST_COLUMNS, Run, load
from src.models.v2_2.config import CONFIG
from src.models.v2_2.evaluate import CONTROL, EQUAL_WEIGHTS, paired_tests
from src.models.v2_2.forecasters import (
    Training,
    attempt,
    forecast,
    graph_network,
    training_origins,
)
from src.models.v2_2.graphs import build
from src.models.v2_2.panel import Panel, load_panel
from src.models.v2_2.robustness import GRAPHS, rows
from src.models.v2_2.run import over_origins, require_complete, task_list

SETTINGS = CONFIG["extensions"]
NETWORKS = CONFIG["models"]["graph"]


def _noise(history: np.ndarray) -> np.ndarray:
    """Residual variance of an AR(1) for each column."""
    return np.array([np.polyfit(series[:-1], series[1:], 1, full=True)[1][0] / (len(series) - 3) for series in history.T])


def _log_determinant(matrix: np.ndarray) -> float:
    """For a positive definite matrix; one that is not raises LinAlgError."""
    return 2 * np.log(np.diag(np.linalg.cholesky(matrix))).sum()


def shrunk_regression(y: np.ndarray, x: np.ndarray, noise: np.ndarray, unit: np.ndarray, tightness: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
    """Regression with a conjugate normal-inverse-Wishart prior: posterior-mean slopes, the chosen tightness and the log likelihoods.

    The first columns of x are the first lags of y, with prior mean 1 on a variable's own lag and 0 elsewhere. The last column
    is the constant. unit is the prior precision of the other columns at tightness 1. The tightness with the highest marginal
    likelihood is used (Giannone, Lenza and Primiceri, 2015); the likelihoods leave out a constant.
    """
    n = y.shape[1]
    prior_mean, degrees = np.zeros((x.shape[1], n)), n + 2
    prior_mean[:n] = np.eye(n)

    def posterior(value: float) -> tuple[float, np.ndarray]:
        precision = np.append(unit / value**2, 1e-6)
        total = x.T @ x + np.diag(precision)
        slopes = np.linalg.solve(total, x.T @ y + precision[:, None] * prior_mean)
        error, shift = y - x @ slopes, slopes - prior_mean
        scatter = np.diag(noise) + error.T @ error + shift.T @ (precision[:, None] * shift)
        likelihood = n / 2 * (np.log(precision).sum() - _log_determinant(total)) - (len(y) + degrees) / 2 * _log_determinant(scatter)
        return likelihood, slopes

    fits = [posterior(value) for value in tightness]
    likelihoods = np.array([likelihood for likelihood, _ in fits])
    best = int(likelihoods.argmax())
    return fits[best][1], float(tightness[best]), likelihoods


def minnesota_bvar(history: np.ndarray, steps: int, lags: int, tightness: np.ndarray) -> tuple[np.ndarray, float]:
    """history [quarter, country]. The forecast and the chosen tightness."""
    x = np.column_stack([*(history[lags - lag:-lag] for lag in range(1, lags + 1)), np.ones(len(history) - lags)])
    noise = _noise(history)
    slopes, chosen, _ = shrunk_regression(history[lags:], x, noise, np.concatenate([lag**2 * noise for lag in range(1, lags + 1)]), tightness)
    path = list(history[-lags:])
    for _ in range(steps):
        path.append(np.append(np.concatenate(path[:-lags - 1:-1]), 1.0) @ slopes)
    return path[-1], chosen


def global_var(history: np.ndarray, steps: int, weights: np.ndarray, tightness: np.ndarray) -> tuple[np.ndarray, float]:
    """history [quarter, country, variable]. Country models with current and lagged foreign averages, solved jointly.

    Returns the forecast and the median of the countries' chosen tightness.
    """
    _, n, k = history.shape
    foreign = weights @ history
    constant, now, lagged, chosen = np.zeros((n, k)), np.zeros((n, k, n, k)), np.zeros((n, k, n, k)), []
    for i in range(n):
        columns, unit = [history[:-1, i]], [_noise(history[:, i])]
        if weights[i].any():
            columns += [foreign[1:, i], foreign[:-1, i]]
            unit += [_noise(foreign[:, i])] * 2
        slopes, value, _ = shrunk_regression(history[1:, i], np.column_stack([*columns, np.ones(len(history) - 1)]), unit[0], np.concatenate(unit), tightness)
        chosen.append(value)
        constant[i] = slopes[-1]
        now[i, :, i], lagged[i, :, i] = np.eye(k), slopes[:k].T
        if weights[i].any():
            now[i] -= slopes[k:2 * k].T[:, None, :] * weights[i][None, :, None]
            lagged[i] += slopes[2 * k:3 * k].T[:, None, :] * weights[i][None, :, None]
    now, lagged = now.reshape(n * k, n * k), lagged.reshape(n * k, n * k)
    state = history[-1].ravel()
    for _ in range(steps):
        state = np.linalg.solve(now, constant.ravel() + lagged @ state)
    return state.reshape(n, k), float(np.median(chosen))


def rivals(panel: Panel, h: int, t: int) -> Iterator[pd.DataFrame]:
    """The BVAR and the global VAR on three graphs. A failed or infinite forecast becomes persistence and is flagged."""
    known = np.isfinite(panel.cpi[:t]).all(axis=1) & np.isfinite(panel.energy[:t]).all(axis=1)
    both = np.stack([panel.cpi[:t], panel.energy[:t]], axis=-1)[known]
    low, high, count = SETTINGS["tightness"]
    tightness, trade = np.geomspace(low, high, count), panel.trade[t - 4:t].sum(axis=0)

    def bvar() -> tuple[np.ndarray, float]:
        return minnesota_bvar(both[..., 0], h + 1, SETTINGS["bvar_lags"], tightness)

    def gvar(graph: str) -> tuple[np.ndarray, float]:
        mean, chosen = global_var(both, h + 1, build(trade, graph, np.random.default_rng(0)), tightness)
        return mean[:, 0], chosen

    for model, graph, fit in [("bvar", "none", bvar), *(("gvar", graph, partial(gvar, graph)) for graph in GRAPHS)]:
        result = attempt(model, fit)
        mean, setting = (panel.cpi[t - 1], "failed") if result is None else (result[0], f"tightness {result[1]:.3g}")
        yield rows(panel, h, t, mean, model=model, graph_variant=graph, seed="deterministic", setting=setting, fallback=result is None)


def tune(name: str, panel: Panel, h: int, t: int, graph: str) -> Training:
    """The settings with the lowest error on the last training origins, using only outcomes known before the first of them."""
    options = SETTINGS["tuning"]
    held_out = training_origins(panel, h, t)[-options["held_out"]:]
    train = training_origins(panel, h, held_out[0])
    actual = panel.cpi[[s + h for s in held_out]]
    errors = {}
    for hidden, scale in itertools.product(options["hidden_dim"], options["scale_target"]):
        longest = Training(max(options["steps"]), hidden, scale)
        paths = [graph_network(name, panel, h, train, held_out, seed, graph, longest, tuple(options["steps"])) for seed in options["seeds"]]
        for steps in options["steps"]:
            errors[Training(steps, hidden, scale)] = np.mean([np.abs(path[steps] - actual).mean() for path in paths])
    return min(errors, key=errors.get)


def tuned(panel: Panel, h: int, t: int, seeds: list[int]) -> Iterator[pd.DataFrame]:
    for name, graph in itertools.product(NETWORKS, GRAPHS):
        best = tune(name, panel, h, t, graph)
        setting = f"{best.steps} steps, hidden {best.hidden}, {'scaled' if best.scale_target else 'raw'} target"
        for seed in seeds:
            mean, _ = forecast(name, panel, h, t, seed=seed, variant=graph, training=best)
            yield rows(panel, h, t, mean, model=f"{name}_tuned", graph_variant=graph, seed=str(seed), setting=setting, fallback=False)


def comparisons() -> list[tuple[str, tuple[str, str], tuple[str, str]]]:
    """(family, tested model and graph, comparator model and graph)"""
    models = [*(f"{name}_tuned" for name in NETWORKS), "gvar"]
    links = [("links", (model, "import_share"), (model, other)) for model in models for other in (CONTROL, EQUAL_WEIGHTS)]
    others = [("bvar", "none"), ("gvar", "import_share")]
    return links + [("rivals", (name, graph), other) for name in NETWORKS for graph in CONFIG["graph_variants"] for other in others]


def _run_origin(job: tuple[int, int, list[int]]) -> pd.DataFrame:
    (h, t, seeds), panel = job, load_panel()
    return pd.concat([*rivals(panel, h, t), *tuned(panel, h, t, seeds)], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", type=Path, metavar="FOLDER", help="every tenth origin and two seeds, written to FOLDER; skips the commit check")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    run = Run(args.trial or EXTENSIONS, trial=bool(args.trial), design=("docs/research_protocol_v2_3_extensions.md",))
    seeds, panel = CONFIG["seeds"][:2] if args.trial else CONFIG["seeds"], load_panel()
    tasks = task_list(panel)[::10] if args.trial else task_list(panel)
    benchmark = None if args.trial else load(BENCHMARK, "forecasts", FORECAST_COLUMNS)  # a missing file stops the run here, not after an hour
    forecasts = pd.concat(over_origins(_run_origin, [(h, t, seeds) for h, t in tasks], args.workers, run), ignore_index=True)
    require_complete(forecasts, len(tasks) * len(panel.countries) * (1 + len(GRAPHS) + len(NETWORKS) * len(GRAPHS) * len(seeds)))
    tables = {"forecasts": forecasts}
    if benchmark is not None:
        tables["tests"] = paired_tests(pd.concat([benchmark, forecasts]), pairs=comparisons())
    run.save(tables, seeds=seeds)


if __name__ == "__main__":
    main()
