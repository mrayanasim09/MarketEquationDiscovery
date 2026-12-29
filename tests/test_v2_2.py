"""Checks for the corrected benchmark. Each guards against a flaw found in v2.1."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.acquisition.common import sha256
from src.models.provenance import build_execution_provenance
from src.models.v2_2 import forecasters
from src.models.v2_2.config import CONFIG, CONFIG_PATH
from src.models.v2_2.evaluate import paired_tests
from src.models.v2_2.forecasters import (
    forecast,
    ridge_fit_predict,
    shrinkage_var_forecast,
    training_origins,
)
from src.models.v2_2.graphs import GRAPH_VARIANTS, build
from src.models.v2_2.panel import DATA_FILES, load_panel
from src.models.v2_2.run import calibration_tasks, interval_scales, task_list

GRAPH_MODELS = CONFIG["models"]["graph"]


@pytest.fixture(scope="module")
def panel():
    return load_panel()


def test_import_share_weights_a_country_by_its_own_suppliers(panel):
    trade = panel.trade[-1]
    austria, germany = panel.countries.index("AUT"), panel.countries.index("DEU")
    share = build(trade, "import_share", np.random.default_rng(0))
    assert share[austria, germany] == pytest.approx(trade[germany, austria] / trade[:, austria].sum())
    assert share[austria, germany] > 0.3  # Germany is Austria's largest supplier


@pytest.mark.parametrize("variant", GRAPH_VARIANTS)
def test_graphs_have_no_self_loop_and_rows_sum_to_one(panel, variant):
    graph = build(panel.trade[-1], variant, np.random.default_rng(0))
    assert np.all(np.diag(graph) == 0)
    np.testing.assert_allclose(graph.sum(axis=1), 0 if variant == "identity_no_trade" else 1)


def test_top_k_keeps_the_largest_suppliers():
    trade = np.array([[0.0, 2.0, 3.0], [4.0, 0.0, 6.0], [7.0, 8.0, 0.0]])  # [exporter, importer]
    np.testing.assert_array_equal(build(trade, "top_k_incoming", np.random.default_rng(0), top_k=1), [[0, 0, 1], [0, 0, 1], [0, 1, 0]])


def test_random_graphs_are_not_shared_between_seeds(panel, monkeypatch):
    drawn = {}
    for seed in (42, 43):
        streams = drawn.setdefault(seed, [])
        monkeypatch.setattr(forecasters, "build", lambda trade, variant, rng, streams=streams: (streams.append(rng.integers(2**62)), build(trade, variant, rng))[1])
        forecast("gcn", panel, 1, panel.index("2015Q1"), seed=seed, variant="degree_preserving_random")
    assert not set(drawn[42]) & set(drawn[43])


def test_provenance_records_the_data_the_run_reads():
    record = build_execution_provenance(CONFIG_PATH, DATA_FILES)
    assert all(f"{path.name}:sha256:{sha256(path)}" in record["dataset_version"] for path in DATA_FILES)


@pytest.mark.parametrize("model", GRAPH_MODELS)
@pytest.mark.parametrize("variant", GRAPH_VARIANTS)
def test_own_history_changes_the_forecast_under_every_graph(panel, model, variant):
    t = panel.index("2020Q1")
    changed = panel.copy()
    changed.cpi[t - 1, 0] += 5
    before, _ = forecast(model, panel, 1, t, seed=42, variant=variant)
    after, _ = forecast(model, changed, 1, t, seed=42, variant=variant)
    assert abs(after[0] - before[0]) > 0.05


@pytest.mark.parametrize("model", GRAPH_MODELS)
def test_control_equals_a_trade_model_without_trade(panel, model):
    t = panel.index("2018Q1")
    no_trade = panel.copy()
    no_trade.trade[:] = 0
    control, _ = forecast(model, panel, 1, t, seed=42, variant="identity_no_trade")
    emptied, _ = forecast(model, no_trade, 1, t, seed=42, variant="import_share")
    np.testing.assert_array_equal(control, emptied)


@pytest.mark.parametrize("model", GRAPH_MODELS)
def test_control_ignores_other_countries_at_forecast_time(panel, model):
    t = panel.index("2020Q1")
    changed = panel.copy()
    changed.cpi[t - 1, 1:] += 5
    # Scaling uses training rows only, so row t-1 of other countries can only enter through a graph.
    before, _ = forecast(model, panel, 1, t, seed=42, variant="identity_no_trade")
    after, _ = forecast(model, changed, 1, t, seed=42, variant="identity_no_trade", train_panel=panel)
    assert after[0] == before[0]


@pytest.mark.parametrize("horizon", CONFIG["horizons"])
def test_no_model_sees_the_origin_quarter_or_later(panel, horizon):
    t = panel.index("2019Q3")
    assert all(s + horizon < t for s in training_origins(panel, horizon, t))
    future = panel.copy()
    future.cpi[t:] = 99.0
    future.energy[t:] = 99.0
    future.trade[t:] = 1e12
    future.prices[t:] = 1e6
    for group, names in CONFIG["models"].items():
        for name in names:
            seed = 42 if group in ("neural", "graph") else None
            variant = "import_share" if group == "graph" else "none"
            np.testing.assert_array_equal(
                forecast(name, panel, horizon, t, seed=seed, variant=variant)[0],
                forecast(name, future, horizon, t, seed=seed, variant=variant)[0],
                err_msg=name,
            )


def test_an_unfinished_fit_is_recorded_as_a_fallback(panel, monkeypatch):
    t = panel.index("2017Q1")
    value, fallback = forecast("dynamic_factor", panel, 1, t)
    assert not fallback.any() and np.abs(value - panel.cpi[t - 1]).max() > 0.01
    monkeypatch.setattr(forecasters, "MAX_ITERATIONS", 5)
    value, fallback = forecast("dynamic_factor", panel, 1, t)
    assert fallback.all()
    np.testing.assert_array_equal(value, panel.cpi[t - 1])


def test_linear_models_recover_a_non_zero_mean():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 3))
    assert ridge_fit_predict(x, 5 + 0 * x[:, 0], np.zeros((1, 3)), penalty=1.0)[0] == pytest.approx(5, abs=1e-6)
    history = 5 + rng.normal(scale=0.1, size=(300, 4))
    np.testing.assert_allclose(shrinkage_var_forecast(history, 8, penalty=1.0), 5, atol=0.1)


def test_calibration_uses_no_outcome_from_the_test_period(panel):
    first_test = panel.index(CONFIG["test_origins"][0])
    tasks = calibration_tasks(panel)
    assert {h for h, _ in tasks} == set(CONFIG["horizons"])
    assert all(t + h < first_test for h, t in tasks)


def test_task_list_covers_the_test_period(panel):
    counts = pd.Series([h for h, _ in task_list(panel)]).value_counts().to_dict()
    assert counts == {1: 35, 2: 34, 4: 32}


def test_interval_scale_is_the_root_mean_square_error():
    frame = pd.DataFrame({"model": "a", "graph_variant": "none", "horizon": [1, 1, 2, 2], "mean": 0.0, "actual": [3.0, 4.0, 1.0, 1.0]})
    scales = interval_scales(frame)
    assert scales[("a", "none", 1)] == pytest.approx(np.sqrt(12.5))
    assert scales[("a", "none", 2)] == pytest.approx(1.0)


def _forecast_frame(errors: dict[tuple[str, str], float]) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    rows = []
    for (model, variant), error in errors.items():
        for origin in pd.period_range("2017Q1", periods=30, freq="Q"):
            for seed in ("42", "43"):
                rows.append({"model": model, "graph_variant": variant, "seed": seed, "horizon": 1, "forecast_origin": str(origin),
                             "country": "AUT", "mean": error + rng.normal(scale=0.05), "actual": 0.0})
    return pd.DataFrame(rows)


def test_paired_tests_find_a_known_difference():
    errors = {("gcn", v): 1.0 for v in GRAPH_VARIANTS} | {("temporal_graph", v): 1.0 for v in GRAPH_VARIANTS}
    errors[("gcn", "import_share")] = 0.5
    errors |= {(c, "none"): 1.0 for c in CONFIG["comparators"]}
    result = paired_tests(_forecast_frame(errors), horizons=[1])
    primary = result[result.family == "primary"]
    assert len(primary) == 2 * (7 + 6)
    hit = primary[(primary.model == "gcn") & (primary.graph_variant == "import_share") & (primary.comparator == "identity_no_trade")].iloc[0]
    assert hit.loss_difference == pytest.approx(-0.5, abs=0.05) and hit.p_value_bh < 0.001
    assert (result.p_value_bh >= result.p_value - 1e-12).all()
