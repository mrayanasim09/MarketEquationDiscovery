"""Checks for the network autoregression, the anchored networks, the simulation and the tests used on them."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from src.models.v2_2 import followup
from src.models.v2_2.evaluate import (
    clark_west,
    fixed_interval,
    fixed_smoothing_p,
    split_error,
)
from src.models.v2_2.followup import (
    anchored,
    panel_tests,
    seasonal_network_ar,
    simulated_panel,
)
from src.models.v2_2.forecasters import NETWORKS, training_origins
from src.models.v2_2.graphs import build
from src.models.v2_2.panel import load_panel


def _later(panel, t):
    later = panel.copy()
    later.cpi[t:], later.energy[t:], later.trade[t:], later.prices[t:] = 99, 99, 1e12, 1e6
    return later


@pytest.mark.parametrize("graph", ["import_share", "uniform", "identity_no_trade"])
def test_network_autoregression_matches_a_regression_with_a_dummy_per_country(graph):
    panel, h, t = load_panel(), 2, 40
    changes, quarters = 100 * np.diff(np.log(panel.prices[:t]), axis=0), np.arange(1, t)
    season = np.stack([changes[quarters % 4 == k].mean(axis=0) for k in range(4)])
    x, n = changes - season[quarters % 4], changes.shape[1]
    weights = [build(panel.trade[q], graph, np.random.default_rng(0)) for q in quarters]
    design = np.vstack([np.column_stack([np.diag(x[q]), weights[q] @ x[q]]) for q in range(t - 2)])
    beta = np.linalg.lstsq(design, x[1:].ravel(), rcond=None)[0]
    state, path = x[-1], [changes[-1]]
    for q in range(t, t + h + 1):
        state = beta[:n] * state + beta[n] * (weights[-1] @ state)
        path.append(state + season[q % 4])
    expected = 100 * (np.exp(np.sum(path, axis=0) / 100) - 1)
    np.testing.assert_allclose(seasonal_network_ar(panel, h, t, graph), expected)
    np.testing.assert_array_equal(seasonal_network_ar(panel, h, t, graph), seasonal_network_ar(_later(panel, t), h, t, graph))


@pytest.mark.parametrize("name", NETWORKS)
def test_anchored_networks_see_no_later_data_and_the_control_ignores_trade(name, monkeypatch):
    monkeypatch.setattr(followup, "STEPS", (2, 4))
    panel, t = load_panel(), 28
    for h in (1, 4):
        steps, base = anchored(name, panel, h, t, "import_share", [42])
        later_steps, later = anchored(name, _later(panel, t), h, t, "import_share", [42])
        assert steps == later_steps
        np.testing.assert_array_equal(base[42], later[42])
    other_trade = replace(panel, trade=panel.trade[:, ::-1, ::-1].copy())
    for graph in ("identity_no_trade", "uniform"):
        np.testing.assert_array_equal(anchored(name, panel, 1, t, graph, [42])[1][42], anchored(name, other_trade, 1, t, graph, [42])[1][42])
    assert np.abs(anchored(name, other_trade, 1, t, "import_share", [42])[1][42] - anchored(name, panel, 1, t, "import_share", [42])[1][42]).max() > 1e-6


def test_early_stopping_trains_only_on_outcomes_known_before_the_held_out_origins(monkeypatch):
    panel, h, t, seen = load_panel(), 4, 28, []

    def record(name, panel, horizon, train, new, seed, graph, training, stops=()):
        seen.append((train, new, training.steps))
        right = panel.cpi[[s + horizon for s in new]] if stops else np.zeros((len(new), len(panel.countries)))
        return {steps: right + (steps != 20) for steps in stops or (training.steps,)}

    monkeypatch.setattr(followup, "graph_network", record)
    assert anchored("gcn", panel, h, t, "uniform", [42])[0] == 20
    (train, held_out, _), final = seen
    assert held_out == training_origins(panel, h, t)[-8:]
    assert max(train) + h < held_out[0] and max(held_out) + h < t
    assert final == (training_origins(panel, h, t), [t], 20)


def test_links_are_found_when_the_simulated_spillover_is_strong_and_not_when_it_is_absent():
    panel = load_panel()
    for spillover, low, high in ((0.0, -0.1, 0.1), (0.6, 0.4, 0.75)):
        found = []
        for seed in range(5):
            fake = simulated_panel(panel, spillover, "calm", seed)
            log = 100 * np.log(fake.prices)
            x = np.diff(log, axis=0)
            x = x - np.stack([x[k::4].mean(axis=0) for k in range(4)])[np.arange(len(x)) % 4]
            linked = np.stack([build(panel.trade[q], "import_share", np.random.default_rng(0)) @ x[q - 1] for q in range(1, len(x))])
            centre = lambda v: (v - v.mean(axis=1, keepdims=True)).ravel()  # noqa: E731
            found.append(np.linalg.lstsq(np.column_stack([centre(x[:-1]), centre(linked)]), centre(x[1:]), rcond=None)[0][1])
        assert low < np.mean(found) < high
        assert np.isnan(fake.cpi[:4]).all() and np.isfinite(fake.cpi[4:]).all()
        np.testing.assert_allclose(fake.cpi[4], 100 * (fake.prices[4] / fake.prices[0] - 1))


def test_the_other_tests_find_a_strong_spillover_more_often_than_an_absent_one():
    found = {b: pd.concat([panel_tests((n, b, "calm")) for n in range(8)]) for b in (0.0, 0.6)}
    assert len(found[0.0]) == 8 * 4 and not found[0.0].duplicated(["panel", "test", "tested", "reference"]).any()
    rate = {b: tests.groupby(["test", "tested", "reference"]).found.mean() for b, tests in found.items()}
    key = ("clark_west", "import_share", "identity_no_trade")
    assert rate[0.6][key] >= 0.75 and rate[0.0][key] <= 0.25
    assert found[0.6][found[0.6].test == "relative"].change.mean() < found[0.0][found[0.0].test == "relative"].change.mean()


def test_clark_west_matches_the_formula_and_averages_seeds():
    rng = np.random.default_rng(3)
    base = pd.DataFrame([{"forecast_origin": q, "country": c, "seed": s} for q in range(20) for c in "ab" for s in (0, 1)])
    base["actual"] = base.groupby(["forecast_origin", "country"]).ngroup().map(dict(enumerate(rng.normal(size=40))))
    small, large = (base.assign(mean=rng.normal(size=len(base))) for _ in range(2))
    y, f0, f1 = (frame.groupby(["forecast_origin", "country"])[column].mean().to_numpy() for frame, column in ((base, "actual"), (small, "mean"), (large, "mean")))
    gain = ((y - f0) ** 2 - ((y - f1) ** 2 - (f0 - f1) ** 2)).reshape(20, 2).mean(axis=1)
    statistic, p_value = clark_west(large, small)
    assert statistic == pytest.approx(gain.mean())
    assert p_value == pytest.approx(fixed_smoothing_p(gain) / 2 if gain.mean() > 0 else 1 - fixed_smoothing_p(gain) / 2)


def test_split_error_parts_add_up_and_the_relative_part_has_mean_zero():
    frame = pd.DataFrame([{"model": "m", "graph_variant": "g", "seed": s, "horizon": 1, "forecast_origin": q, "country": c} for s in range(2) for q in range(3) for c in "abc"])
    frame["mean"], frame["actual"] = np.random.default_rng(0).normal(size=(2, len(frame)))
    common, relative = split_error(frame)
    np.testing.assert_allclose((common["mean"] - frame.actual) + (relative["mean"] - frame.actual), frame["mean"] - frame.actual)
    np.testing.assert_allclose((relative["mean"] - frame.actual).groupby([frame.seed, frame.forecast_origin]).mean(), 0, atol=1e-12)


def test_fixed_interval_excludes_zero_exactly_when_the_test_rejects():
    noise = np.random.default_rng(1).normal(size=35)
    for shift in np.linspace(0.1, 1, 40):
        low, _ = fixed_interval(noise + shift)
        assert (low > 0) == (fixed_smoothing_p(noise + shift) <= 0.05)
