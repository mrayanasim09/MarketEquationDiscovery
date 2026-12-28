"""Paired tests on absolute errors, averaged over countries and seeds at each origin."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.evaluate_benchmark_engine_v2_1 import (
    _bh_monotone,
    _dm_hln,
    _moving_block_ci,
)
from src.models.v2_2.config import CONFIG

CONTROL, EQUAL_WEIGHTS = "identity_no_trade", "uniform"


def comparisons() -> list[tuple[str, tuple[str, str], tuple[str, str]]]:
    """(family, tested model and graph, comparator model and graph)"""
    out = []
    for model in CONFIG["models"]["graph"]:
        for variant in CONFIG["graph_variants"]:
            for reference in (CONTROL, EQUAL_WEIGHTS):
                if variant not in (CONTROL, reference):
                    out.append(("primary", (model, variant), (model, reference)))
            out += [("secondary", (model, variant), (other, "none")) for other in CONFIG["comparators"]]
    return out


def paired_tests(forecasts: pd.DataFrame, horizons: list[int] | None = None, draws: int | None = None) -> pd.DataFrame:
    """One Diebold-Mariano test per comparison and horizon, adjusted within each family."""
    error = (forecasts["mean"] - forecasts["actual"]).abs()
    losses = error.groupby([forecasts.model, forecasts.graph_variant, forecasts.horizon, forecasts.forecast_origin]).mean()
    rows = []
    for horizon in horizons or CONFIG["horizons"]:
        for family, tested, reference in comparisons():
            difference = (losses[(*tested, horizon)] - losses[(*reference, horizon)]).sort_index()
            if difference.isna().any():
                raise ValueError(f"origins differ between {tested} and {reference} at h={horizon}")
            values = difference.to_numpy(float)
            # The target is horizon + 1 quarters after the last known inflation figure.
            statistic, p_value = _dm_hln(values, horizon + 1)
            low, high = _moving_block_ci(values, CONFIG["bootstrap"]["block_length"], draws or CONFIG["bootstrap"]["draws"], np.random.default_rng(20261229))
            rows.append({
                "family": family, "model": tested[0], "graph_variant": tested[1], "horizon": horizon,
                "comparator": reference[1] if family == "primary" else reference[0],
                "loss_difference": values.mean(), "dm_stat": statistic, "p_value": p_value,
                "ci_low": low, "ci_high": high, "origins": len(values),
            })
    result = pd.DataFrame(rows)
    result["p_value_bh"] = result.groupby("family")["p_value"].transform(_bh_monotone)
    return result
