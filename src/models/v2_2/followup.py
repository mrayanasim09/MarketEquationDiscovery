"""Checks made after a critical review: python -m src.models.v2_2.followup, then again with --simulate

The design is docs/research_protocol_v2_3_followup.md. It adds a seasonal network autoregression, networks that
start from the seasonal forecast, and simulated panels with a known spillover. Earlier results are never changed.
"""
from __future__ import annotations

import argparse
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from src.models.results import FOLLOWUP, SIMULATION, Run
from src.models.v2_2.config import CONFIG
from src.models.v2_2.forecasters import (
    NETWORKS,
    Training,
    graph_network,
    training_origins,
)
from src.models.v2_2.graphs import build
from src.models.v2_2.panel import Panel, load_panel
from src.models.v2_2.robustness import GRAPHS, rows
from src.models.v2_2.run import over_origins, require_complete, task_list

ANCHORED = Training(scale_target=True, weight_decay=0.01, anchored=True)
STEPS, HELD_OUT = (5, 10, 20, 40, 80), 8
PANELS, SPILLOVERS, SHOCKS, OWN, NOISE, REFIT = 100, (0.0, 0.3, 0.6), ("calm", "surge"), 0.3, 0.55, 4


def _season_means(changes: np.ndarray, quarters: np.ndarray) -> np.ndarray:
    return np.stack([changes[quarters % 4 == k].mean(axis=0) for k in range(4)])


def seasonal_changes(prices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Quarterly log price changes in percent, each country's average for the season, and the changes less that average."""
    quarters, changes = np.arange(1, len(prices)), np.diff(100 * np.log(prices), axis=0)
    season = _season_means(changes, quarters)
    return changes, season, changes - season[quarters % 4]


def seasonal_network_ar(panel: Panel, h: int, t: int, graph: str) -> np.ndarray:
    """AR(1) in seasonally adjusted price changes, plus one common coefficient on the partners' last value."""
    changes, season, adjusted = seasonal_changes(panel.prices[:t])
    weights = [build(panel.trade[q], graph, np.random.default_rng(0)) for q in range(1, t)]
    partners = np.stack([w @ x for w, x in zip(weights, adjusted, strict=True)])
    before, y, linked = adjusted[:-1], adjusted[1:], partners[:-1]
    # The own coefficients are partialled out country by country; what is left gives the common one.
    slope = lambda x: (before * x).sum(axis=0) / (before**2).sum(axis=0)  # noqa: E731
    rest, target = linked - before * slope(linked), y - before * slope(y)
    common = (rest * target).sum() / (rest**2).sum() if rest.any() else 0.0
    own = slope(y - common * linked)
    state, path = adjusted[-1], list(changes[-3:])
    for q in range(t, t + h + 1):
        state = own * state + common * (weights[-1] @ state)
        path.append(state + season[q % 4])
    return 100 * (np.exp(np.sum(path[-4:], axis=0) / 100) - 1)


def anchored(name: str, panel: Panel, h: int, t: int, graph: str, seeds: list[int], new: list[int] | None = None) -> tuple[int, dict[int, np.ndarray]]:
    """The number of steps with the lowest error on the last training origins, and each seed's forecasts for new."""
    origins = training_origins(panel, h, t)
    held_out = origins[-HELD_OUT:]
    train, actual = training_origins(panel, h, held_out[0]), panel.cpi[[s + h for s in held_out]]
    paths = [graph_network(name, panel, h, train, held_out, seed, graph, replace(ANCHORED, steps=STEPS[-1]), STEPS) for seed in seeds]
    best = min(STEPS, key=lambda steps: np.mean([np.abs(path[steps] - actual).mean() for path in paths]))
    return best, {seed: graph_network(name, panel, h, origins, new or [t], seed, graph, replace(ANCHORED, steps=best))[best] for seed in seeds}


def _run_origin(job: tuple[int, int, list[int]]) -> pd.DataFrame:
    (h, t, seeds), panel, frames = job, load_panel(), []
    for graph in GRAPHS:
        frames.append(rows(panel, h, t, seasonal_network_ar(panel, h, t, graph), model="seasonal_gnar", graph_variant=graph, seed="deterministic", setting="none"))
        for name in NETWORKS:
            steps, forecasts = anchored(name, panel, h, t, graph, seeds)
            frames += [rows(panel, h, t, mean[0], model=f"{name}_anchored", graph_variant=graph, seed=str(seed), setting=f"{steps} steps") for seed, mean in forecasts.items()]
    return pd.concat(frames, ignore_index=True)


def simulated_panel(panel: Panel, spillover: float, shock: str, seed: int, own: float = OWN, energy_shock: str | None = None) -> Panel:
    """A panel with the actual trade, seasons and size of shocks, and a known effect of import partners.

    In the surge design the common path is the actual one in every panel. Energy inflation is a second draw without
    a spillover, with the same kind of common shock unless energy_shock names another.
    """
    rng = np.random.default_rng([seed, int(10 * spillover), SHOCKS.index(shock)])
    quarters, (_, season, adjusted) = np.arange(1, len(panel.quarters)), seasonal_changes(panel.prices)
    average = adjusted.mean(axis=1)
    weights = [build(panel.trade[q], "import_share", rng) for q in quarters]

    def prices(effect: float, shock: str) -> np.ndarray:
        innovation = np.append(average[0], average[1:] - (own + effect) * average[:-1])
        if shock == "calm":
            innovation = rng.normal(0, innovation[: panel.index("2021Q1") - 1].std(), len(innovation))
        x = [innovation[0] + rng.normal(0, NOISE, len(panel.countries))]
        for q in range(1, len(quarters)):
            x.append(own * x[-1] + effect * weights[q - 1] @ x[-1] + innovation[q] + rng.normal(0, NOISE, len(panel.countries)))
        return 100 * np.exp(np.vstack([np.zeros(len(panel.countries)), np.cumsum(x + season[quarters % 4], axis=0)]) / 100)

    def yearly(index: np.ndarray) -> np.ndarray:
        return np.vstack([np.full((4, index.shape[1]), np.nan), 100 * (index[4:] / index[:-4] - 1)])

    index = prices(spillover, shock)
    return replace(panel, prices=index, cpi=yearly(index), energy=yearly(prices(0.0, energy_shock or shock)))


def simulated_forecasts(panel: Panel, seeds: list[int]) -> Iterator[pd.DataFrame]:
    """One step ahead. The networks are fitted once a year; the autoregression every quarter."""
    h, origins = 1, [t for h, t in task_list(panel) if h == 1]
    for graph in GRAPHS:
        for t in origins:
            yield rows(panel, h, t, seasonal_network_ar(panel, h, t, graph), model="seasonal_gnar", graph_variant=graph, seed="deterministic")
        for start in range(0, len(origins), REFIT):
            new = origins[start:start + REFIT]
            train = training_origins(panel, h, new[0])
            results = {(name, seed): graph_network(name, panel, h, train, new, seed, graph, Training())[Training().steps]
                       for name in CONFIG["models"]["graph"] for seed in seeds}
            for name in NETWORKS:
                results |= {(f"{name}_anchored", seed): mean for seed, mean in anchored(name, panel, h, new[0], graph, seeds, new)[1].items()}
            for (name, seed), mean in results.items():
                yield from (rows(panel, h, t, mean[k], model=name, graph_variant=graph, seed=str(seed)) for k, t in enumerate(new))


def _run_panel(job: tuple[int, float, str]) -> pd.DataFrame:
    """The MAE of each model at each origin of one simulated panel."""
    number, spillover, shock = job
    frame = pd.concat(simulated_forecasts(simulated_panel(load_panel(), spillover, shock, number), CONFIG["seeds"][:2]))
    frame["mae"] = (frame["mean"] - frame["actual"]).abs()
    return frame.groupby(["model", "graph_variant", "forecast_origin"], as_index=False).mae.mean().assign(panel=number, spillover=spillover, shock=shock)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", type=Path, metavar="FOLDER", help="every twentieth origin and two seeds, or one panel per design, written to FOLDER; skips the commit check")
    parser.add_argument("--simulate", action="store_true", help="run the simulated panels instead; takes hours")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    # Two commands, so that each records the commit its own workers read.
    run = Run(args.trial or (SIMULATION if args.simulate else FOLLOWUP), trial=bool(args.trial), design=("docs/research_protocol_v2_3_followup.md",))
    seeds, panel = CONFIG["seeds"][:2] if args.trial or args.simulate else CONFIG["seeds"], load_panel()
    if args.simulate:
        jobs = [(number, spillover, shock) for number in range(1 if args.trial else PANELS) for spillover in SPILLOVERS for shock in SHOCKS]
        simulation = pd.concat(over_origins(_run_panel, jobs, args.workers, run), ignore_index=True)
        models, origins = 1 + len(CONFIG["models"]["graph"]) + len(NETWORKS), sum(h == 1 for h, _ in task_list(panel))
        if not np.isfinite(simulation.mae).all() or len(simulation) != len(jobs) * models * len(GRAPHS) * origins:
            raise RuntimeError("the simulation is incomplete")
        return run.save({"simulation": simulation}, seeds=seeds)
    tasks = task_list(panel)[::20] if args.trial else task_list(panel)
    forecasts = pd.concat(over_origins(_run_origin, [(h, t, seeds) for h, t in tasks], args.workers, run), ignore_index=True)
    require_complete(forecasts, len(tasks) * len(panel.countries) * len(GRAPHS) * (1 + len(NETWORKS) * len(seeds)))
    run.save({"forecasts": forecasts}, seeds=seeds)


if __name__ == "__main__":
    main()
