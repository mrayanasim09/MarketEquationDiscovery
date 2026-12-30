"""The retest: does inflation in import partners predict a country's inflation one month later?

Not frozen yet. See docs/superpowers/specs/2026-12-28-correct-then-retest-design.md.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

LAGS = (0, 1, 2, 11, 12)
HAC_LAGS = 12
PLACEBOS = 1999
SMALLEST_EFFECT = 0.15
EXCLUDED = ("EST", "LVA", "LTU", "ROU")
CAPITALS = {
    "AUT": (48.2, 16.4), "BEL": (50.8, 4.4), "BGR": (42.7, 23.3), "CYP": (35.2, 33.4), "CZE": (50.1, 14.4),
    "DEU": (52.5, 13.4), "DNK": (55.7, 12.6), "ESP": (40.4, -3.7), "EST": (59.4, 24.8), "FIN": (60.2, 24.9),
    "FRA": (48.9, 2.4), "GRC": (38.0, 23.7), "HRV": (45.8, 16.0), "HUN": (47.5, 19.0), "IRL": (53.3, -6.3),
    "ITA": (41.9, 12.5), "LTU": (54.7, 25.3), "LUX": (49.6, 6.1), "LVA": (56.9, 24.1), "MLT": (35.9, 14.5),
    "NLD": (52.4, 4.9), "POL": (52.2, 21.0), "PRT": (38.7, -9.1), "ROU": (44.4, 26.1), "SVK": (48.1, 17.1),
    "SVN": (46.1, 14.5), "SWE": (59.3, 18.1),
}


def distances(countries: list[str]) -> np.ndarray:
    """Great-circle distances between capitals in km, with zeros on the diagonal."""
    lat, lon = np.radians([CAPITALS[c] for c in countries]).T
    cosine = np.sin(lat)[:, None] * np.sin(lat) + np.cos(lat)[:, None] * np.cos(lat) * np.cos(lon[:, None] - lon)
    km = 6371 * np.arccos(np.clip(cosine, -1, 1))
    np.fill_diagonal(km, 0)
    return km


def shares(flows: np.ndarray) -> np.ndarray:
    """Zero the diagonal and scale each row to sum to 1."""
    flows = flows * (1 - np.eye(flows.shape[-1]))
    total = flows.sum(-1, keepdims=True)
    if not (total > 0).all():
        raise ValueError("a country has no imports in at least one period")
    return flows / total


def distance_weights(countries: list[str]) -> np.ndarray:
    km = distances(countries)
    return shares(np.divide(1, km, out=np.zeros_like(km), where=km > 0))


def import_weights(quarterly_exports: dict[pd.Period, np.ndarray], month: pd.Period) -> np.ndarray:
    """Row i: shares of i's imports by source, over the four complete quarters before `month`."""
    quarter = month.asfreq("Q")
    return shares(sum(quarterly_exports[quarter - k] for k in range(1, 5)).T)


def estimate(
    inflation: np.ndarray, months: pd.PeriodIndex, origins: np.ndarray, trade: np.ndarray, distance: np.ndarray,
    rng: np.random.Generator, placebos: int = PLACEBOS, controls: tuple[np.ndarray, ...] = (), horizon: int = 1,
) -> dict[str, float]:
    """Effect of import-weighted partner inflation at the origin on own inflation `horizon` months later.

    `inflation` is month by country, `trade` is origin by country by country.
    The placebo relabels the countries of the trade network and leaves everything else alone.
    """
    n_origins, n = len(origins), inflation.shape[1]
    if origins.min() < max(LAGS) or origins.max() + horizon >= len(inflation):
        raise ValueError(f"each origin needs {max(LAGS)} earlier months and {horizon} later")
    calendar = months[origins + horizon].month.to_numpy()
    same = (calendar[:, None] == calendar).astype(float)
    same /= same.sum(1, keepdims=True)

    def within(x: np.ndarray) -> np.ndarray:
        """Remove month effects and country-by-calendar-month effects."""
        x = x - x.mean(1, keepdims=True)
        return x - (same @ x.reshape(n_origins, -1)).reshape(x.shape)

    now = inflation[origins]
    regressors = [inflation[origins - lag] for lag in LAGS] + [now @ distance.T] + [c[origins] for c in controls]
    basis = np.linalg.qr(np.column_stack([within(x).ravel() for x in regressors]))[0]

    def residual(x: np.ndarray) -> np.ndarray:
        return x - basis @ (basis.T @ x)

    labels = np.column_stack([np.arange(n)] + [rng.permutation(n) for _ in range(placebos)])
    # W[p][:, p] @ x equals (W @ x[inverse p])[p], which needs one matrix product for all relabellings.
    partner = np.take_along_axis(trade @ now[:, np.argsort(labels, axis=0)], labels[None], axis=1)
    partner = residual(within(partner).reshape(n_origins * n, -1))
    outcome = residual(within(inflation[origins + horizon]).ravel())
    effects = partner.T @ outcome / (partner**2).sum(0)

    scores = (partner * (outcome[:, None] - effects * partner)).reshape(n_origins, n, -1).sum(1)
    variances = (scores**2).sum(0) + 2 * sum(
        (1 - k / (HAC_LAGS + 1)) * (scores[k:] * scores[:-k]).sum(0) for k in range(1, HAC_LAGS + 1)
    )
    errors = np.sqrt(variances) / (partner**2).sum(0)
    error, t = errors[0], np.abs(effects / errors)
    return {
        "effect": effects[0],
        "error": error,
        "low": effects[0] - 1.645 * error,
        "high": effects[0] + 1.645 * error,
        "placebo_p": (1 + (effects[1:] >= effects[0]).sum()) / (1 + placebos),
        "placebo_t": (1 + (t[1:] >= t[0]).sum()) / (1 + placebos),  # two-sided on t, for the paper; the decision uses placebo_p
    }


def decide(result: dict[str, float]) -> str:
    if result["placebo_p"] < 0.05 and result["low"] > 0 and result["effect"] >= SMALLEST_EFFECT:
        return "supported"
    return "no meaningful effect" if result["high"] < SMALLEST_EFFECT else "inconclusive"


def load(prices_csv: list[Path], trade_csv: list[Path], countries: list[str]) -> tuple[dict[str, pd.DataFrame], dict, int]:
    """Monthly log changes in percent by price series, quarterly exports as [exporter, importer],
    and the number of missing trade values, which count as zero.
    """
    prices = pd.concat(map(pd.read_csv, prices_csv))
    changes = {}
    for series, rows in prices.groupby("variable"):
        index = rows.pivot(index="observation_date", columns="entity_id", values="value")[countries]
        index.index = pd.PeriodIndex(index.index, freq="M")
        if index.isna().any().any() or len(index) != (index.index[-1] - index.index[0]).n + 1:
            raise ValueError(f"{series} has missing months")
        changes[series] = (100 * np.log(index).diff()).iloc[1:]

    trade = pd.concat(map(pd.read_csv, trade_csv))
    trade = trade[trade.exporter.isin(countries) & trade.importer.isin(countries)]
    trade = trade.dropna(subset="trade_value")
    if trade.duplicated(["exporter", "importer", "observation_period"]).any():
        raise ValueError("a trade value appears more than once")
    period = pd.PeriodIndex(trade.observation_period, freq="M")
    span = pd.period_range(period.min(), period.max(), freq="M")
    if period.nunique() != len(span):
        raise ValueError(f"trade has no values at all for {', '.join(map(str, span.difference(period)))}")
    expected = len(countries) * (len(countries) - 1) * len(span)
    trade["quarter"] = period.asfreq("Q")
    exports = {
        quarter: rows.pivot_table(index="exporter", columns="importer", values="trade_value", aggfunc="sum")
        .reindex(index=countries, columns=countries).fillna(0).to_numpy()
        for quarter, rows in trade.groupby("quarter")
    }
    return changes, exports, expected - len(trade)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prices", type=Path, nargs="+", required=True)
    parser.add_argument("--trade", type=Path, nargs="+", required=True)
    parser.add_argument("--first", required=True, help="first origin, YYYY-MM")
    parser.add_argument("--last", required=True, help="last origin, YYYY-MM")
    parser.add_argument("--series", default="HICP_CP00_INDEX", help="price series to use")
    args = parser.parse_args()
    countries = sorted(set(pd.concat(map(pd.read_csv, args.trade)).exporter) - set(EXCLUDED))
    changes, exports, missing = load(args.prices, args.trade, countries)
    inflation = changes[args.series]
    months = inflation.index
    origins = np.flatnonzero((months >= pd.Period(args.first, "M")) & (months <= pd.Period(args.last, "M")))
    trade = np.stack([import_weights(exports, months[t]) for t in origins])
    result = estimate(
        inflation.to_numpy(), months, origins, trade, distance_weights(countries), np.random.default_rng(1)
    )
    counts = {"countries": len(countries), "origins": len(origins), "missing_trade_values": missing}
    print(json.dumps({**counts, **result, "decision": decide(result)}))


if __name__ == "__main__":
    main()
