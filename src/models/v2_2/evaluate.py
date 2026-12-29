"""Paired tests of two forecasts on absolute errors, averaged over countries and seeds at each origin.

Everything between two sets of forecasts and a test result is here: aligned losses, the lag rule,
both kinds of p-value, the interval and the adjustment for many tests.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import pandas as pd
from scipy import stats

from src.models.v2_2.config import CONFIG

CONTROL, EQUAL_WEIGHTS = "identity_no_trade", "uniform"
Version = tuple[str, str]  # model and graph


def comparisons() -> list[tuple[str, Version, Version]]:
    """The benchmark's tests: (family, tested version, comparator)."""
    out = []
    for model in CONFIG["models"]["graph"]:
        for variant in CONFIG["graph_variants"]:
            for reference in (CONTROL, EQUAL_WEIGHTS):
                if variant not in (CONTROL, reference):
                    out.append(("primary", (model, variant), (model, reference)))
            out += [("secondary", (model, variant), (other, "none")) for other in CONFIG["comparators"]]
    return out


def origin_losses(forecasts: pd.DataFrame, by: list[str]) -> pd.Series:
    """MAE over countries and seeds, by the given columns, horizon, graph and origin."""
    return (forecasts["mean"] - forecasts["actual"]).abs().groupby([forecasts[key] for key in [*by, "horizon", "graph_variant", "forecast_origin"]]).mean()


def compare(tested: pd.Series, reference: pd.Series, horizon: int) -> dict[str, float]:
    """One paired test. The losses are indexed by origin; a negative difference means the tested forecast is better."""
    if set(tested.index) != set(reference.index):
        raise ValueError(f"origins differ at h={horizon}")
    difference = (tested - reference).sort_index().to_numpy(float)
    # The target is horizon + 1 quarters after the last known inflation figure.
    statistic, p_value = _dm_hln(difference, horizon + 1)
    return {"loss_difference": difference.mean(), "dm_stat": statistic, "p_value": p_value,
            "p_value_fixed": fixed_smoothing_p(difference), "origins": len(difference)}


def adjust(p_values: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values."""
    adjusted = pd.Series(np.nan, index=p_values.index, dtype=float)
    valid = p_values.dropna().sort_values()
    if valid.empty:
        return adjusted
    raw = valid.to_numpy(float) * len(valid) / np.arange(1, len(valid) + 1)
    adjusted.loc[valid.index] = np.minimum(np.minimum.accumulate(raw[::-1])[::-1], 1.0)
    return adjusted


def paired_tests(forecasts: pd.DataFrame, horizons: list[int] | None = None, pairs: list | None = None) -> pd.DataFrame:
    """One test per comparison and horizon, adjusted within each family."""
    losses = origin_losses(forecasts, ["model"])
    result = pd.DataFrame([
        {"family": family, "model": tested[0], "graph_variant": tested[1], "horizon": horizon,
         "comparator": reference[1] if tested[0] == reference[0] else reference[0],
         **compare(losses[(tested[0], horizon, tested[1])], losses[(reference[0], horizon, reference[1])], horizon)}
        for horizon in horizons or CONFIG["horizons"] for family, tested, reference in pairs or comparisons()
    ])
    by_family = result.groupby("family")
    return result.assign(p_value_bh=by_family["p_value"].transform(adjust), p_value_fixed_bh=by_family["p_value_fixed"].transform(adjust))


def interval(tests: pd.DataFrame, level: float = 0.95) -> tuple[pd.Series, pd.Series]:
    """Confidence limits from the standard error of the Diebold-Mariano test."""
    margin = stats.t.ppf(0.5 + level / 2, tests.origins - 1) * (tests.loss_difference / tests.dm_stat).abs()
    return tests.loss_difference - margin, tests.loss_difference + margin


def _dm_hln(difference: np.ndarray, horizon: int) -> tuple[float, float]:
    """Diebold-Mariano test with the Harvey-Leybourne-Newbold correction: statistic and two-sided p-value.

    The variance uses Bartlett weights with horizon - 1 lags.
    """
    n, lag = len(difference), min(horizon - 1, len(difference) - 1)
    if n < 3:
        return float("nan"), float("nan")
    centered = difference - difference.mean()
    variance = float(np.mean(centered * centered))
    for step in range(1, lag + 1):
        covariance = float(np.sum(centered[step:] * centered[:-step])) / n  # n, not n - step, keeps the variance positive
        variance += 2 * (1 - step / (lag + 1)) * covariance
    if variance <= 0:
        return float("nan"), float("nan")
    statistic = difference.mean() / math.sqrt(variance / n)
    statistic *= math.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    return float(statistic), float(2 * stats.t.sf(abs(statistic), df=n - 1))


def _fixed_smoothing_t(values: np.ndarray) -> np.ndarray:
    """t statistic with Bartlett weights and bandwidth sqrt(n), along the last axis (Coroneo and Iacone, 2020)."""
    n = values.shape[-1]
    bandwidth, centred = int(np.sqrt(n)), values - values.mean(axis=-1, keepdims=True)
    variance = (centred**2).mean(axis=-1)
    for k in range(1, bandwidth):
        variance = variance + 2 * (1 - k / bandwidth) * (centred[..., k:] * centred[..., :-k]).sum(axis=-1) / n
    return values.mean(axis=-1) / np.sqrt(variance / n)


@lru_cache
def _fixed_smoothing_null(n: int) -> np.ndarray:
    """Sorted absolute statistics for 100,000 series of independent normal values."""
    return np.sort(np.abs(_fixed_smoothing_t(np.random.default_rng(n).standard_normal((100_000, n)))))


def fixed_smoothing_p(difference: np.ndarray) -> float:
    """Two-sided p-value against the simulated distribution of the statistic."""
    if np.ptp(difference) == 0:
        return float("nan")
    null = _fixed_smoothing_null(len(difference))
    above = len(null) - np.searchsorted(null, abs(_fixed_smoothing_t(difference)))
    return float((above + 1) / (len(null) + 1))


def fixed_interval(difference: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Confidence limits for a mean loss difference that match fixed_smoothing_p."""
    critical = np.quantile(_fixed_smoothing_null(len(difference)), level)
    margin = critical * abs(difference.mean() / _fixed_smoothing_t(difference))
    return difference.mean() - margin, difference.mean() + margin


def clark_west(larger: pd.DataFrame, smaller: pd.DataFrame) -> tuple[float, float]:
    """Clark and West (2007) for nested models: the adjusted gain in squared error and a one-sided fixed-smoothing p-value.

    Both frames hold one model at one horizon. Forecasts are averaged over seeds first.
    """
    keys = ["forecast_origin", "country"]
    both = larger.groupby(keys)[["mean", "actual"]].mean().join(smaller.groupby(keys)["mean"].mean().rename("small"))
    if both.isna().any().any():
        raise ValueError("the two models cover different forecasts")
    gain = (both.actual - both.small) ** 2 - (both.actual - both["mean"]) ** 2 + (both.small - both["mean"]) ** 2
    gain = gain.groupby("forecast_origin").mean().to_numpy()
    two_sided = fixed_smoothing_p(gain)
    return float(gain.mean()), two_sided / 2 if gain.mean() > 0 else 1 - two_sided / 2


def split_error(forecasts: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecasts whose errors are only the part shared by all countries, and only the rest."""
    keys = [key for key in ("model", "setting", "graph_variant", "seed", "horizon", "forecast_origin") if key in forecasts]
    error = forecasts["mean"] - forecasts["actual"]
    common = error.groupby([forecasts[key] for key in keys]).transform("mean")
    return forecasts.assign(mean=forecasts["actual"] + common), forecasts.assign(mean=forecasts["mean"] - common)
