"""Checks for the robustness run and the tables built from it."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.models.v2_2.evaluate import interval
from src.models.v2_2.forecasters import SEASONAL, seasonal_forecast
from src.models.v2_2.panel import load_panel
from src.models.v2_2.robustness import linear_forecast


@pytest.mark.parametrize("version", SEASONAL)
def test_seasonal_forecast_continues_a_repeating_pattern(version):
    changes = np.tile([0.01, 0.0, 0.02, np.log(1.02) - 0.03], 10)  # 2% a year with a fixed seasonal pattern
    index = 100 * np.exp(np.cumsum(changes))[:, None]
    for h in (1, 2, 4):
        assert seasonal_forecast(index, h, 30, version)[0] == pytest.approx(2.0)


def test_seasonal_forecast_uses_no_later_price():
    index = 100 + np.random.default_rng(0).random((40, 3)).cumsum(axis=0)
    later = index.copy()
    later[30:] = 1e6
    np.testing.assert_array_equal(seasonal_forecast(index, 4, 30), seasonal_forecast(later, 4, 30))


def test_linear_forecast_uses_no_later_data_and_the_control_ignores_trade():
    panel, t = load_panel(), 40
    later, no_trade = panel.copy(), panel.copy()
    later.cpi[t:], later.energy[t:], later.trade[t:], no_trade.trade[:] = 99, 99, 1e12, 0
    for slopes in ("pooled", "country intercepts", "by country"):
        base = linear_forecast(panel, 1, t, "import_share", slopes, 2, True)
        np.testing.assert_array_equal(base, linear_forecast(later, 1, t, "import_share", slopes, 2, True))
        control = linear_forecast(panel, 1, t, "identity_no_trade", slopes, 2, True)
        np.testing.assert_array_equal(control, linear_forecast(no_trade, 1, t, "identity_no_trade", slopes, 2, True))
        assert np.abs(base - control).max() > 1e-3


def test_interval_excludes_zero_exactly_when_the_test_rejects():
    edge = stats.t.ppf(0.975, 34)
    tests = pd.DataFrame({"loss_difference": [-1.0, -1.0], "dm_stat": [-edge * 1.01, -edge * 0.99], "origins": 35})
    low, high = interval(tests)
    assert high[0] < 0 < high[1] and (low < 0).all()
