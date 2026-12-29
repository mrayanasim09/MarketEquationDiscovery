"""How often the retest reaches each decision when the true effect is known. Uses 2010-2025 data only."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src.retest.spillover import (
    CAPITALS,
    EXCLUDED,
    LAGS,
    decide,
    distance_weights,
    estimate,
    import_weights,
    load,
)

PRICES = [Path("data/raw/v2/macro/macro_observations.csv"), Path("data/raw/retest/core_prices.csv")]
TRADE = [Path("data/raw/v2/trade/trade_observations.csv"), Path("data/raw/retest/trade.csv")]
ORIGINS, BURN_IN = 119, 60


@lru_cache(maxsize=1)
def setup(group: str, series: str) -> dict:
    """Everything a simulated history needs, fitted to 2010-2025."""
    kept = set(CAPITALS) - set(EXCLUDED)
    countries = sorted({"23": kept, "24": kept | {"ROU"}, "27": set(CAPITALS)}[group])
    changes, exports, _ = load(PRICES, TRADE, countries)
    y = changes[series]
    first = next(i for i, month in enumerate(y.index) if month >= pd.Period("2011-02", "M"))
    weights = np.stack([import_weights(exports, y.index[max(t, first)]) for t in range(len(y))])
    return {"countries": countries, "y": y.to_numpy(), "months": y.index, "first": first, "trade": weights,
            "distance": distance_weights(countries)}


def simulate(job: tuple) -> list[dict]:
    """One batch of simulated histories. `noise` sets how the shocks are drawn; `falling` adds a disinflation in one country."""
    group, effect, noise, falling, series, seed, runs = job
    s = setup(group, series)
    y, months, trade, distance, n = s["y"], s["months"], s["trade"], s["distance"], len(s["countries"])
    rng = np.random.default_rng(seed)
    t = np.arange(s["first"], len(y) - 1)
    calendar = months.month.to_numpy()

    def within(x: np.ndarray) -> np.ndarray:
        x = x - x.mean(1, keepdims=True)
        for month in range(1, 13):
            rows = calendar[t + 1] == month
            x[rows] -= x[rows].mean(0)
        return x

    lags = [within(y[t - lag]).ravel() for lag in LAGS]
    if noise == "blocks":  # keep six-month runs of shocks, net of partner and neighbour inflation
        lags += [within(y[t] @ distance.T).ravel(), within(np.einsum("tij,tj->ti", trade[t], y[t])).ravel()]
    x, target = np.column_stack(lags), within(y[t + 1]).ravel()
    slope = np.linalg.lstsq(x, target, rcond=None)[0]
    shocks = (target - x @ slope).reshape(-1, n)
    season = np.stack([y[calendar == month].mean(0) for month in range(1, 13)])
    common = y.mean(1) - season[calendar - 1].mean(1)

    length, block = ORIGINS + BURN_IN, 6 if noise == "blocks" else 1
    origins = np.arange(length - ORIGINS - 1, length - 1)
    path = np.zeros((length, n))
    if falling:  # extra monthly inflation in one country, which fades over the first five years
        name, extra = falling
        path[:, s["countries"].index(name)] = np.interp(np.arange(length) - origins[0], [0, 60], [float(extra), 0])
    results = []
    for _ in range(runs):
        starts = rng.integers(0, len(shocks) - block + 1, length // block + 1)
        e = shocks[(starts[:, None] + np.arange(block)).ravel()[:length]] * rng.choice([-1, 1])
        z = path.copy()
        for now in range(max(LAGS) + 1, length - 1):
            own = sum(slope[k] * (z[now - lag] - path[now - lag]) for k, lag in enumerate(LAGS))
            z[now + 1] = path[now + 1] + own + effect * (trade[now] @ z[now]) + e[now]
        history = z + season[calendar[:length] - 1] + common[rng.integers(0, len(common), length)][:, None]
        result = estimate(history, months[:length], origins, trade[origins], distance, rng, placebos=199)
        results.append({**result, "decision": decide(result)})
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=300)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--groups", nargs="+", default=["23"])
    parser.add_argument("--effects", nargs="+", type=float, default=[0, 0.15, 0.3])
    parser.add_argument("--falling", nargs=2, metavar=("COUNTRY", "PERCENT"), help="disinflation, such as ROU 2.5")
    parser.add_argument("--series", default="HICP_CP00_INDEX")
    args = parser.parse_args()
    cases = [(g, b, noise) for g in args.groups for noise in ("months", "blocks") for b in args.effects]
    batch = args.runs // 6
    jobs = [(*case, args.falling, args.series, 1000 * i + k, batch) for i, case in enumerate(cases) for k in range(6)]
    with ProcessPoolExecutor(args.workers) as pool:
        batches = list(pool.map(simulate, jobs))
    print("| Countries | Shocks | True effect | Mean estimate | Placebo and interval | Supported | No effect | Inconclusive |")
    print("|---|---|---|---|---|---|---|---|")
    for i, (group, effect, noise) in enumerate(cases):
        rows = sum(batches[6 * i : 6 * i + 6], [])
        share = {k: v / len(rows) for k, v in Counter(r["decision"] for r in rows).items()}
        both = np.mean([r["placebo_p"] < 0.05 and r["low"] > 0 for r in rows])
        mean = np.mean([r["effect"] for r in rows])
        print(f"| {group} | {noise} | {effect} | {mean:.2f} | {both:.0%} | {share.get('supported', 0):.0%} "
              f"| {share.get('no meaningful effect', 0):.0%} | {share.get('inconclusive', 0):.0%} |")


if __name__ == "__main__":
    main()
