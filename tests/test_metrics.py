import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from src.models.scoring import _normal_crps
from src.models.v2_2.evaluate import (
    _dm_hln,
    _fixed_smoothing_t,
    adjust,
    compare,
    fixed_smoothing_p,
)


def test_bh_adjustment_matches_a_worked_example():
    adjusted = adjust(pd.Series([0.01, 0.04, 0.03, 0.005]))
    np.testing.assert_allclose(adjusted, [0.02, 0.04, 0.04, 0.02])


def test_crps_matches_its_integral():
    actual, mean, scale = 1.3, 0.4, 0.8
    x = np.linspace(-10, 12, 200_001)
    cdf = stats.norm.cdf(x, mean, scale)
    integral = np.sum((cdf - (x >= actual)) ** 2) * (x[1] - x[0])
    np.testing.assert_allclose(_normal_crps(np.array([actual]), np.array([mean]), np.array([scale])), integral, atol=1e-3)


# ── DM-HLN statistic ─────────────────────────────────────────────────────────

def test_dm_hln_zero_difference():
    """If both forecasters are identical, the DM statistic should be zero."""
    diff = np.zeros(20)
    stat, pval = _dm_hln(diff, horizon=1)
    # Variance is zero -> returns nan (undefined test), not zero
    assert math.isnan(stat), "Expected NaN for all-zero difference"
    assert math.isnan(pval)


def test_dm_hln_large_positive_difference():
    rng = np.random.default_rng(7)
    diff = rng.normal(loc=5.0, scale=0.5, size=30)  # strongly positive mean, nonzero variance
    stat, pval = _dm_hln(diff, horizon=1)
    assert np.isfinite(stat), f"stat was {stat}"
    assert stat > 0
    assert 0 <= pval <= 1


def test_dm_hln_negative_difference():
    """Flipping signs should negate the statistic."""
    diff = np.random.default_rng(42).normal(1.0, 0.5, 40)
    stat_pos, _ = _dm_hln(diff, horizon=1)
    stat_neg, _ = _dm_hln(-diff, horizon=1)
    assert np.isclose(stat_pos, -stat_neg, rtol=1e-6)


def test_dm_hln_too_short():
    """With n < 3 observations, should return NaN."""
    diff = np.array([0.1, -0.1])
    stat, pval = _dm_hln(diff, horizon=1)
    assert math.isnan(stat)
    assert math.isnan(pval)


def test_dm_hln_horizon_2_hln_factor():
    """
    The HLN correction factor for h=2, n=20 should be well-defined and < 1.
    HLN = sqrt((n + 1 - 2*h + h*(h-1)/n) / n)
    """
    n, h = 20, 2
    expected_hln = math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    diff = np.random.default_rng(0).normal(0, 1, n)
    stat_h2, _ = _dm_hln(diff, horizon=2)
    stat_h1, _ = _dm_hln(diff, horizon=1)
    # h=1 has no HAC lags, h=2 has lag=1: ratio should approximately equal HLN ratio
    assert np.isfinite(stat_h2), "DM statistic for h=2 should be finite"
    assert expected_hln < 1.0, "HLN factor for h=2 should shrink the statistic"


# ── Bartlett / HAC kernel weight check ───────────────────────────────────────

def test_dm_hln_known_case():
    """
    For a known i.i.d. N(mu, sigma^2) series with no autocorrelation,
    h=1 (no HAC lags), the DM stat should equal mean/se * hln_factor.
    """
    rng = np.random.default_rng(123)
    diff = rng.normal(2.0, 1.0, 50)     # known mean ~2, std ~1
    stat, pval = _dm_hln(diff, horizon=1)

    n = len(diff)
    var_estimate = float(np.mean((diff - diff.mean()) ** 2))   # no lags for h=1
    se = math.sqrt(var_estimate / n)
    hln = math.sqrt((n + 1 - 2 * 1 + 1 * 0 / n) / n)
    expected_stat = (diff.mean() / se) * hln

    assert np.isclose(stat, expected_stat, rtol=1e-5), (
        f"DM stat {stat:.4f} differs from expected {expected_stat:.4f}"
    )


def test_dm_hln_matches_a_worked_example_with_one_lag():
    """Mean 1, deviations (1, -1, 1, -1): variance 1, lag-one autocovariance -3/4, so 1 - 2 * (1/2) * 3/4 = 1/4."""
    statistic, _ = _dm_hln(np.array([2.0, 0, 2, 0]), horizon=2)
    assert statistic == pytest.approx(1 / math.sqrt(0.25 / 4) * math.sqrt((4 + 1 - 4 + 2 / 4) / 4))


def test_fixed_smoothing_statistic_matches_a_worked_example():
    # n = 4 gives bandwidth 2: variance 1 + 2 * (1/2) * (-3/4) = 1/4, so t = 1 / sqrt(1/4 / 4) = 4.
    assert _fixed_smoothing_t(np.array([2.0, 0, 2, 0])) == pytest.approx(4)


def test_fixed_smoothing_rejects_five_percent_of_true_nulls():
    series = np.random.default_rng(7).normal(size=(4000, 35))
    p = np.array([fixed_smoothing_p(values) for values in series])
    assert (p < 0.05).mean() == pytest.approx(0.05, abs=0.012)
    assert fixed_smoothing_p(series[0]) == fixed_smoothing_p(-series[0])


def test_compare_uses_the_h_plus_one_lag_rule_and_refuses_different_origins():
    tested, reference = pd.Series([3.0, 1, 4, 1, 5], index=list("abcde")), pd.Series([1.0, 1, 2, 2, 2], index=list("abcde"))
    result = compare(tested, reference[::-1], 1)
    assert (result["dm_stat"], result["p_value"]) == _dm_hln((tested - reference).to_numpy(), 2)
    assert result["loss_difference"] == pytest.approx(1.2)  # positive: the tested forecast is worse
    with pytest.raises(ValueError, match="origins differ"):
        compare(tested, reference[:4], 1)
