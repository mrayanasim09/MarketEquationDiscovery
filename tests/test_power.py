"""Checks for the regression, the simulated panels and the forecasts without a network."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from src.models.v2_2.followup import seasonal_changes, simulated_panel
from src.models.v2_2.panel import load_panel
from src.models.v2_2.power import (
    average_ar,
    monthly_estimates,
    panel_tests,
    spillover,
    surge_difference,
)


def test_the_regression_recovers_the_simulated_spillover():
    panel = load_panel()
    for size in (0.0, 0.6):
        results = [spillover(simulated_panel(panel, size, "surge", n)) for n in range(8)]
        assert abs(np.mean([r["estimate"] for r in results]) - size) < 0.15
        rejected = np.mean([r["p_value"] < 0.05 for r in results])
        assert rejected == 1 if size else rejected <= 0.25


def test_common_shocks_do_not_change_the_regression_and_dropped_quarters_do_not_enter():
    panel, rng = load_panel(), np.random.default_rng(1)
    plain = spillover(panel)
    keep = np.arange(len(panel.quarters) - 1) < 40
    changed = panel.prices.copy()
    changed[45:] *= np.exp(rng.normal(size=changed[45:].shape))
    assert plain["periods"] == len(panel.quarters) - 2
    np.testing.assert_allclose(spillover(replace(panel, prices=changed), keep)["estimate"], spillover(panel, keep)["estimate"])


def test_the_placebo_is_rare_for_a_strong_spillover_and_common_without_one():
    panel = load_panel()
    assert spillover(simulated_panel(panel, 0.6, "calm", 0), draws=100)["placebo"] < 0.05
    assert np.mean([spillover(simulated_panel(panel, 0.0, "calm", n), draws=50)["placebo"] for n in range(5)]) > 0.2


def test_the_surge_difference_is_the_gap_between_the_two_coefficients_and_finds_none_when_simulated_without_one():
    tables = [surge_difference(simulated_panel(load_panel(), 0.6, "surge", n)).set_index("sample") for n in range(6)]
    for table in tables:
        outside, inside, gap = table.estimate
        np.testing.assert_allclose(gap, inside - outside)
    assert abs(np.mean([table.estimate["difference"] for table in tables])) < 0.3
    assert np.mean([table.estimate.iloc[:2].mean() for table in tables]) > 0.4


def test_the_monthly_estimates_cover_their_periods_and_report_the_two_sided_placebo():
    table = monthly_estimates().set_index("sample")
    assert table.periods.to_list() == [178, 119, 59, 178, 178] and table.countries.to_list() == [23, 23, 23, 23, 27]
    assert (table.low < table.estimate).all() and (table.estimate < table.high).all()
    # The estimates are positive, so counting both signs and dividing by the errors cannot match the one-sided count.
    assert (table.placebo > table.placebo_one_sided).all()


def test_average_ar_uses_no_later_prices_and_matches_a_hand_calculation():
    panel, t, h = load_panel(), 30, 1
    later = panel.prices.copy()
    later[t:] = np.nan
    forecast = average_ar(panel, h, t)
    np.testing.assert_array_equal(forecast, average_ar(replace(panel, prices=later), h, t))
    changes, season, x = seasonal_changes(panel.prices[:t])
    common = x.mean(axis=1)
    apart = x[:, 0] - common
    lag = lambda v: (v[:-1] @ v[1:]) / (v[:-1] @ v[:-1])  # noqa: E731
    path = [*changes[-2:, 0], *(common[-1] * lag(common) ** k + apart[-1] * lag(apart) ** k + season[(t + k - 1) % 4][0] for k in (1, 2))]
    np.testing.assert_allclose(forecast[0], 100 * (np.exp(sum(path) / 100) - 1))


def test_energy_follows_the_surge_unless_told_otherwise():
    panel = load_panel()
    same, calm = (simulated_panel(panel, 0.0, "surge", 0, energy_shock=shock) for shock in (None, "calm"))
    np.testing.assert_array_equal(same.cpi, calm.cpi)
    assert np.nanmax(same.energy.mean(axis=1)) > 10 > np.nanmax(calm.energy.mean(axis=1))


def test_the_other_tests_find_a_strong_spillover_more_often_than_an_absent_one():
    found = {b: pd.concat([panel_tests((n, b, "calm", 0.3)) for n in range(8)]) for b in (0.0, 0.6)}
    assert len(found[0.0]) == 8 * 8 and not found[0.0].duplicated(["panel", "test", "tested", "reference"]).any()
    rate = {b: tests.groupby(["test", "tested", "reference"]).found.mean() for b, tests in found.items()}
    for key in (("clark_west", "import_share", "identity_no_trade"), ("regression", "import_share", "identity_no_trade")):
        assert rate[0.6][key] >= 0.75 and rate[0.0][key] <= 0.25
