"""What the tests in the paper could have found: python -m src.models.v2_2.power

The design is in sections 5 and 6 of docs/research_protocol_v2_3_followup.md. It estimates the spillover in the actual
panel, counts how often each test finds a known one in simulated panels, and forecasts with the EU average in place
of a network. All of it was added after the main results were known.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from src.models.results import POWER, Run
from src.models.v2_2.config import CONFIG
from src.models.v2_2.evaluate import (
    clark_west,
    fixed_smoothing_p,
    origin_losses,
    split_error,
)
from src.models.v2_2.followup import (
    PANELS,
    REFIT,
    SHOCKS,
    SPILLOVERS,
    seasonal_changes,
    seasonal_network_ar,
    simulated_panel,
)
from src.models.v2_2.forecasters import Training, graph_network, training_origins
from src.models.v2_2.graphs import build
from src.models.v2_2.panel import Panel, load_panel
from src.models.v2_2.robustness import GRAPHS, rows
from src.models.v2_2.run import over_origins, task_list

OWN_LAGS, DRAWS, BALTICS = (0.3, 0.15, 0.05), 2000, ("EST", "LVA", "LTU")
SURGE = ("2021Q3", "2023Q4")
NO_LINKS, EQUAL = "identity_no_trade", "uniform"


def spillover(panel: Panel, keep: np.ndarray | None = None, countries: np.ndarray | None = None, draws: int = 0) -> dict[str, float]:
    """Least squares of seasonally adjusted price changes on the import-weighted partners' last change.

    Each country has its own lag, and quarter effects take out everything common to all countries, so only the trade
    pattern identifies the coefficient. Errors are clustered by quarter. With draws, the placebo gives the share of
    random relabellings of the trade partners with a t statistic at least as large. keep marks price changes by quarter.
    """
    n = len(panel.countries)
    keep = np.ones(len(panel.quarters) - 1, bool) if keep is None else keep
    countries = np.ones(n, bool) if countries is None else countries
    changes, quarters = np.diff(100 * np.log(panel.prices), axis=0), np.arange(1, len(panel.quarters))
    season = np.stack([changes[keep & (quarters % 4 == k)].mean(axis=0) for k in range(4)])
    x = changes - season[quarters % 4]
    weights = np.stack([build(panel.trade[q], "import_share", np.random.default_rng(0)) for q in quarters[:-1]])
    used = np.zeros((len(x) - 1, n), bool)
    used[np.ix_(keep[1:] & keep[:-1], countries)] = True
    quarter, country = np.nonzero(used)
    controls = np.column_stack([np.where(country[:, None] == np.arange(n), x[:-1][used][:, None], 0.0), quarter[:, None] == np.unique(quarter)])
    basis = np.linalg.qr(controls[:, controls.any(axis=0)])[0]
    rest = lambda z: z - basis @ (basis.T @ z)  # noqa: E731
    y, clusters = rest(x[1:][used]), len(np.unique(quarter))

    def fit(w: np.ndarray) -> tuple[float, float]:
        z = rest(np.einsum("qij,qj->qi", w, x[:-1])[used])
        slope = z @ y / (z @ z)
        scores = np.bincount(quarter, z * (y - slope * z))
        return slope, slope / np.sqrt((scores**2).sum() * clusters / (clusters - 1)) * (z @ z)

    slope, t = fit(weights)
    rng = np.random.default_rng(0)
    placebo = [abs(fit(weights[:, order][:, :, order])[1]) >= abs(t) for order in (rng.permutation(n) for _ in range(draws))]
    return {"estimate": slope, "t": t, "p_value": 2 * stats.t.sf(abs(t), clusters - 1), "placebo": np.mean(placebo) if draws else np.nan, "quarters": clusters}


def actual_estimates(panel: Panel) -> pd.DataFrame:
    names, everywhere = np.array([str(q) for q in panel.quarters[1:]]), np.ones(len(panel.countries), bool)
    always = np.ones(len(names), bool)
    samples = {"all quarters": (always, everywhere), "before 2021": (names < "2021", everywhere),
               "without 2021Q3-2023Q4": ((names < SURGE[0]) | (names > SURGE[1]), everywhere),
               "without the Baltic countries": (always, ~np.isin(panel.countries, BALTICS))}
    return pd.DataFrame([{"sample": name, **spillover(panel, *sample, draws=DRAWS)} for name, sample in samples.items()])


def average_ar(panel: Panel, h: int, t: int) -> np.ndarray:
    """No network: one AR(1) for the average price change of all countries and one per country for its deviation from it."""
    changes, season, adjusted = seasonal_changes(panel.prices[:t])
    common = adjusted.mean(axis=1, keepdims=True)
    slope = lambda v: (v[:-1] * v[1:]).sum(axis=0) / (v[:-1] ** 2).sum(axis=0)  # noqa: E731
    parts = [(part[-1], slope(part)) for part in (common, adjusted - common)]
    path = list(changes[-3:])
    for q in range(t, t + h + 1):
        parts = [(state * lag, lag) for state, lag in parts]
        path.append(sum(state for state, _ in parts) + season[q % 4])
    return 100 * (np.exp(np.sum(path[-4:], axis=0) / 100) - 1)


def panel_tests(job: tuple[int, float, str, float]) -> pd.DataFrame:
    """What each test says in one simulated panel, for the model that made it."""
    number, size, shock, own = job
    panel = simulated_panel(load_panel(), size, shock, number, own)
    frame = pd.concat([rows(panel, h, t, seasonal_network_ar(panel, h, t, graph), graph_variant=graph)
                       for graph in GRAPHS for h, t in task_list(panel) if h == 1])
    losses, relative = (origin_losses(part, []).loc[1] for part in (frame, split_error(frame)[1]))
    calm = ~losses.loc[NO_LINKS].index.str[:4].isin(["2022", "2023"])
    part, found = dict(list(frame.groupby("graph_variant"))), []
    for test, reference, loss in (("mae", NO_LINKS, losses), ("mae without 2022-23", NO_LINKS, losses), ("relative", NO_LINKS, relative), ("relative", EQUAL, relative)):
        tested, other = (loss.loc[graph].to_numpy()[calm if "without" in test else slice(None)] for graph in ("import_share", reference))
        found.append((test, "import_share", reference, 100 * (tested.mean() / other.mean() - 1), tested.mean() < other.mean() and fixed_smoothing_p(tested - other) < 0.05))
    for graph in ("import_share", EQUAL):
        found.append(("clark_west", graph, NO_LINKS, np.nan, clark_west(part[graph], part[NO_LINKS])[1] < 0.05))
    inside = spillover(panel)
    found.append(("regression", "import_share", NO_LINKS, inside["estimate"], inside["estimate"] > 0 and inside["p_value"] < 0.05))
    return pd.DataFrame(found, columns=["test", "tested", "reference", "change", "found"]).assign(panel=number, spillover=size, shock=shock, own=own)


def gcn_with_energy(job: tuple[int, str]) -> pd.DataFrame:
    """The GCN's MAE at h = 1 under the simulation's own training, on a surge panel without a spillover or on the actual data."""
    number, energy = job
    panel = load_panel() if energy == "actual" else simulated_panel(load_panel(), 0.0, "surge", number, energy_shock=energy)
    origins, out = [t for h, t in task_list(panel) if h == 1], []
    for graph in (NO_LINKS, "import_share"):
        for start in range(0, len(origins), REFIT):
            new = origins[start:start + REFIT]
            for seed in CONFIG["seeds"][:2]:
                mean = graph_network("gcn", panel, 1, training_origins(panel, 1, new[0]), new, seed, graph, Training())[Training().steps]
                out += [rows(panel, 1, t, mean[k], graph_variant=graph, seed=str(seed)) for k, t in enumerate(new)]
    return origin_losses(pd.concat(out), []).rename("mae").reset_index().assign(panel=number, energy=energy)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", type=Path, metavar="FOLDER", help="two panels per design, written to FOLDER; skips the commit check")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    run = Run(args.trial or POWER, trial=bool(args.trial), design=("docs/research_protocol_v2_3_followup.md",))
    panel, numbers = load_panel(), range(2 if args.trial else PANELS)
    estimates = actual_estimates(panel)
    forecasts = pd.concat([rows(panel, h, t, average_ar(panel, h, t), model="average_ar", graph_variant="none", seed="deterministic") for h, t in task_list(panel)])
    tests = pd.concat(over_origins(panel_tests, [(n, b, shock, own) for own in OWN_LAGS for shock in SHOCKS for b in SPILLOVERS for n in numbers], args.workers, run))
    energy = pd.concat(over_origins(gcn_with_energy, [(0, "actual"), *((n, shock) for shock in SHOCKS for n in numbers)], args.workers, run))
    if not np.isfinite(forecasts["mean"]).all() or not np.isfinite(energy.mae).all():
        raise RuntimeError("the forecasts are incomplete")
    run.save({"estimates": estimates, "forecasts": forecasts, "tests": tests, "energy": energy})


if __name__ == "__main__":
    main()
