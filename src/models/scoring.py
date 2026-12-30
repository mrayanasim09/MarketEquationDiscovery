"""Error measures: MAE, RMSE, sMAPE, CRPS, and the coverage and width of prediction intervals."""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

KEYS = ["model", "graph_variant", "seed", "horizon"]


def _smape(actual: np.ndarray, mean: np.ndarray) -> np.ndarray:
    """Symmetric Mean Absolute Percentage Error, omitting zero-denominator pairs."""
    denominator = np.abs(actual) + np.abs(mean)
    values = np.full(len(actual), np.nan)
    valid = denominator > 0
    values[valid] = 200.0 * np.abs(actual[valid] - mean[valid]) / denominator[valid]
    return values


def _normal_crps(actual: np.ndarray, mean: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Closed-form CRPS for Normal(mean, scale), with positive finite scales required."""
    if np.any(scale <= 0) or not np.isfinite(scale).all():
        raise ValueError("CRPS requires finite positive predictive scales")
    z = (actual - mean) / scale
    return scale * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1 / math.sqrt(math.pi))


def _origin_mean(frame: pd.DataFrame, values: np.ndarray) -> pd.Series:
    """Compute the cross-country mean of *values* within each forecast origin."""
    return pd.Series(values, index=frame.index).groupby(frame["forecast_origin"]).mean().sort_index()


def score_forecasts(forecasts: pd.DataFrame) -> pd.DataFrame:
    """One row for each model, graph, seed, horizon and metric. Each metric is averaged within an origin first."""
    rows: list[dict[str, Any]] = []
    for values, group in forecasts.groupby(KEYS):
        labels = dict(zip(KEYS, values, strict=True))
        actual, mean = group.actual.to_numpy(float), group["mean"].to_numpy(float)
        abs_loss, square_loss = np.abs(actual - mean), (actual - mean) ** 2
        smape = _smape(actual, mean)
        # Infer a normal scale from the locked 80% interval for proper scoring.
        scale = (group.upper_80.to_numpy(float) - group.lower_80.to_numpy(float)) / (2 * stats.norm.ppf(0.9))
        crps = _normal_crps(actual, mean, scale)
        coverage80 = ((actual >= group.lower_80.to_numpy(float)) & (actual <= group.upper_80.to_numpy(float))).astype(float)
        coverage95 = ((actual >= group.lower_95.to_numpy(float)) & (actual <= group.upper_95.to_numpy(float))).astype(float)
        width80 = group.upper_80.to_numpy(float) - group.lower_80.to_numpy(float)
        width95 = group.upper_95.to_numpy(float) - group.lower_95.to_numpy(float)
        origin_count = int(group.forecast_origin.nunique())
        metrics = {
            "rmse": float(np.sqrt(_origin_mean(group, square_loss).mean())),
            "mae": float(_origin_mean(group, abs_loss).mean()),
            "smape": float(_origin_mean(group, smape).mean()),
            "crps": float(_origin_mean(group, crps).mean()),
            "interval_coverage_80": float(_origin_mean(group, coverage80).mean()),
            "interval_coverage_95": float(_origin_mean(group, coverage95).mean()),
            "interval_width_80": float(_origin_mean(group, width80).mean()),
            "interval_width_95": float(_origin_mean(group, width95).mean()),
        }
        rows.extend({**labels, "metric": name, "value": value, "origin_count": origin_count} for name, value in metrics.items())
    return pd.DataFrame(rows)
