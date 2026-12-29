"""Checks for the retest script, on made-up data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.retest.download import queries, table
from src.retest.spillover import (
    LAGS,
    decide,
    distance_weights,
    estimate,
    import_weights,
)

COUNTRIES = ["AUT", "BEL", "DEU", "ESP", "FRA", "ITA", "NLD", "POL"]


def example(effect: float, seed: int = 0) -> tuple:
    rng = np.random.default_rng(seed)
    months = pd.period_range("2000-01", periods=160, freq="M")
    n = len(COUNTRIES)
    trade = rng.lognormal(0, 1.5, (n, n)) * (1 - np.eye(n))
    trade /= trade.sum(1, keepdims=True)
    y = rng.normal(size=(len(months), n))
    for t in range(len(months) - 1):
        y[t + 1] += effect * trade @ y[t]
    origins = np.arange(12, len(months) - 1)
    return y, months, origins, np.repeat(trade[None], len(origins), 0), distance_weights(COUNTRIES)


def test_effect_and_placebos_match_a_plain_regression_with_dummies():
    y, months, origins, trade, distance = example(0.4)
    result = estimate(y, months, origins, trade, distance, np.random.default_rng(3), placebos=5)
    n = len(COUNTRIES)
    time = np.repeat(np.eye(len(origins)), n, 0)
    country_month = pd.get_dummies(
        [f"{c}{m}" for m in months[origins + 1].month for c in COUNTRIES], dtype=float
    ).to_numpy()
    known = [y[origins - lag].ravel() for lag in LAGS] + [(y[origins] @ distance.T).ravel()]

    def direct(labels: np.ndarray) -> float:
        partner = np.einsum("tij,tj->ti", trade[:, labels][:, :, labels], y[origins]).ravel()
        x = np.column_stack([partner, *known, time, country_month])
        return np.linalg.lstsq(x, y[origins + 1].ravel(), rcond=None)[0][0]

    assert np.isclose(result["effect"], direct(np.arange(n)))
    rng = np.random.default_rng(3)
    placebo = [direct(rng.permutation(n)) for _ in range(5)]
    assert np.isclose(result["placebo_p"], (1 + sum(p >= result["effect"] for p in placebo)) / 6)


def test_planted_effect_is_recovered_on_average():
    runs = [estimate(*example(0.4, seed), np.random.default_rng(1), placebos=99) for seed in range(40)]
    assert abs(np.mean([r["effect"] for r in runs]) - 0.4) < 0.05
    assert np.mean([r["low"] < 0.4 < r["high"] for r in runs]) > 0.75


def test_weights_are_import_shares_from_the_four_quarters_before_the_month():
    quarters = pd.period_range("1999Q1", "2000Q1", freq="Q")
    exports = {q: np.array([[0.0, 1, 1], [3, 0, 1], [1, 1, 0]]) for q in quarters}
    exports[quarters[-1]] = np.full((3, 3), np.nan)  # the current quarter must not be used
    weights = import_weights(exports, pd.Period("2000-03", "M"))
    assert np.allclose(weights[0], [0, 0.75, 0.25])


def test_decision_rule():
    clear = {"effect": 0.3, "low": 0.1, "high": 0.5, "placebo_p": 0.01}
    assert decide(clear) == "supported"
    assert decide({**clear, "placebo_p": 0.05}) == "inconclusive"
    assert decide({**clear, "effect": 0.14, "low": 0.01, "high": 0.2}) == "inconclusive"
    assert decide({**clear, "effect": 0.05, "low": 0.01, "high": 0.14}) == "no meaningful effect"


def test_data_before_2010_cannot_be_requested():
    with pytest.raises(SystemExit):
        queries("2009-12", "2025-12")
    assert all("sinceTimePeriod=2010-01" in url for url in queries("2010-01", "2025-12").values())


def test_table_puts_each_value_with_its_own_codes():
    dataset = {
        "id": ["reporter", "time"], "size": [2, 3], "value": {"1": 10.0, "5": 20.0},
        "dimension": {
            "reporter": {"category": {"index": {"SE": 1, "ES": 0}}},
            "time": {"category": {"index": {"2010-01": 0, "2010-02": 1, "2010-03": 2}}},
        },
    }
    assert table(dataset).values.tolist() == [["ES", "2010-02", 10.0], ["SE", "2010-03", 20.0]]
