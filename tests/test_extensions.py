"""Checks for the Minnesota BVAR, the global VAR and the tuned networks."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.models.v2_2 import extensions
from src.models.v2_2.config import CONFIG
from src.models.v2_2.evaluate import paired_tests
from src.models.v2_2.extensions import (
    comparisons,
    global_var,
    minnesota_bvar,
    rivals,
    shrunk_regression,
    tune,
)
from src.models.v2_2.forecasters import Training, training_origins
from src.models.v2_2.panel import load_panel


def test_marginal_likelihood_matches_the_closed_form_for_one_series():
    series = np.random.default_rng(1).normal(size=30).cumsum()[:, None]
    grid = np.array([0.05, 0.2, 1.0])
    x, y = np.column_stack([series[:-1], np.ones(29)]), series[1:, 0]
    noise = np.sum((y - np.polyval(np.polyfit(x[:, 0], y, 1), x[:, 0])) ** 2) / 27
    likelihoods = shrunk_regression(y[:, None], x, np.array([noise]), np.array([noise]), grid)[2]
    exact = [stats.multivariate_t(x @ [1, 0], noise / 3 * (np.eye(29) + x @ np.diag([v**2 / noise, 1e6]) @ x.T), df=3).logpdf(y) for v in grid]
    np.testing.assert_allclose(np.diff(likelihoods), np.diff(exact), rtol=1e-4)


def test_bvar_is_a_random_walk_when_tight_and_least_squares_when_loose():
    rng, history = np.random.default_rng(0), np.zeros((200, 2))
    for q in range(1, 200):
        history[q] = [1.0, 0.5] + np.array([[0.5, 0.3], [0.0, 0.6]]) @ history[q - 1] + rng.normal(size=2)
    x = np.column_stack([history[:-1], np.ones(199)])
    drift = np.diff(history, axis=0).mean(axis=0)
    np.testing.assert_allclose(minnesota_bvar(history, 3, 1, np.array([1e-5]))[0], history[-1] + 3 * drift, atol=1e-3)
    ols = np.append(history[-1], 1) @ np.linalg.lstsq(x, history[1:], rcond=None)[0]
    np.testing.assert_allclose(minnesota_bvar(history, 1, 1, np.array([1e4]))[0], ols, atol=1e-3)


def test_global_var_matches_a_hand_solved_system():
    """Noise-free data from known country models, so a loose prior finds the coefficients almost exactly."""
    n, k = 4, 2
    rng = np.random.default_rng(0)
    weights = np.array([[0, 0.5, 0.3, 0.2], [0.1, 0, 0.6, 0.3], [0.4, 0.4, 0, 0.2], [0.7, 0.2, 0.1, 0]])
    own, current, before = (rng.uniform(-scale, scale, (n, k, k)) for scale in (0.9, 0.3, 0.2))
    now, lagged = np.eye(n * k), np.zeros((n * k, n * k))
    for i in range(n):
        for j in range(n):
            now[i * k:i * k + k, j * k:j * k + k] -= weights[i, j] * current[i]
            lagged[i * k:i * k + k, j * k:j * k + k] += weights[i, j] * before[i] + (i == j) * own[i]
    history = [rng.normal(size=n * k) * 5]
    for _ in range(9):
        history.append(np.linalg.solve(now, 1 + lagged @ history[-1]))
    exact = np.linalg.solve(now, 1 + lagged @ np.linalg.solve(now, 1 + lagged @ history[-1]))
    loose = global_var(np.array(history).reshape(-1, n, k), 2, weights, np.array([1e5]))[0]
    np.testing.assert_allclose(loose.ravel(), exact, atol=1e-3)


def test_global_var_without_links_is_a_separate_bvar_for_each_country():
    history, grid = np.random.default_rng(0).normal(size=(40, 3, 2)).cumsum(axis=0) * 0.1, np.array([0.1, 0.3, 1.0])
    joint = global_var(history, 2, np.zeros((3, 3)), grid)[0]
    for i in range(3):
        np.testing.assert_allclose(joint[i], minnesota_bvar(history[:, i], 2, 1, grid)[0])


@pytest.mark.parametrize("horizon", CONFIG["horizons"])
def test_rivals_and_tuning_see_no_later_data(horizon, monkeypatch):
    monkeypatch.setattr(extensions, "SETTINGS", {**extensions.SETTINGS, "tuning": {
        "steps": [2, 5], "hidden_dim": [4], "scale_target": [False, True], "held_out": 4, "seeds": [42]}})
    panel = load_panel()
    t, later = panel.index("2017Q1"), panel.copy()
    later.cpi[t:], later.energy[t:], later.trade[t:], later.prices[t:] = 99, 99, 1e12, 1e6
    for before, after in zip(rivals(panel, horizon, t), rivals(later, horizon, t), strict=True):
        np.testing.assert_array_equal(before["mean"], after["mean"])
        assert not before.fallback.any()
    assert tune("gcn", panel, horizon, t, "import_share") == tune("gcn", later, horizon, t, "import_share")


def test_tuning_trains_only_on_outcomes_known_before_the_held_out_origins(monkeypatch):
    panel, h, seen = load_panel(), 4, []
    t = panel.index("2017Q1")

    def record(name, panel, horizon, train, new, seed, variant, training, stops):
        seen.append((train, new))
        # Only 30 steps with four hidden units and a scaled target gets the held-out outcomes right.
        right = panel.cpi[[s + horizon for s in new]]
        return {steps: right + (0 if (steps, training.hidden, training.scale_target) == (30, 4, True) else 1) for steps in stops}

    monkeypatch.setattr(extensions, "graph_network", record)
    assert tune("gcn", panel, h, t, "uniform") == Training(30, 4, True)
    for train, held_out in seen:
        assert held_out == training_origins(panel, h, t)[-4:]
        assert max(train) + h < held_out[0] and max(held_out) + h < t


def test_comparisons_match_the_protocol_and_name_the_right_comparator():
    pairs = comparisons()
    assert [sum(family == name for family, *_ in pairs) * 3 for name in ("links", "rivals")] == [18, 96]
    versions = sorted({version for _, *both in pairs for version in both})
    frame = pd.DataFrame([{"model": model, "graph_variant": graph, "horizon": 1, "forecast_origin": q, "actual": 0.0} for model, graph in versions for q in range(12)])
    frame["mean"] = np.random.default_rng(0).normal(size=len(frame))
    tests = paired_tests(frame, horizons=[1], pairs=pairs)
    assert set(tests[tests.family == "links"].comparator) == {"identity_no_trade", "uniform"}
    assert set(tests[tests.family == "rivals"].comparator) == {"bvar", "gvar"}
