"""Print the numbers that Sections 5 and 6 of the paper quote in the text about the robustness checks."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.models.evaluate_benchmark_engine_v2_1 import _bh_monotone, _dm_hln
from src.models.paper_tables import (
    GRAPH_MODELS,
    HORIZONS,
    ROBUSTNESS,
    interval,
    origin_losses,
)
from src.models.v2_2.config import CONFIG, RESULTS
from src.models.v2_2.evaluate import CONTROL, EQUAL_WEIGHTS
from src.models.v2_2.graphs import build
from src.models.v2_2.panel import load_panel

ADDED = ["ESP", "POL", "PRT", "ROU", "SVK", "SVN", "SWE"]  # not in the 20-country run
TRADE_GRAPHS = [g for g in CONFIG["graph_variants"] if g not in (CONTROL, EQUAL_WEIGHTS, "degree_preserving_random")]


def fixed_smoothing_t(values: np.ndarray) -> np.ndarray:
    """t statistic with Bartlett weights and bandwidth sqrt(n), along the last axis (Coroneo and Iacone, 2020)."""
    n = values.shape[-1]
    bandwidth, centred = int(np.sqrt(n)), values - values.mean(axis=-1, keepdims=True)
    variance = (centred**2).mean(axis=-1)
    for k in range(1, bandwidth):
        variance = variance + 2 * (1 - k / bandwidth) * (centred[..., k:] * centred[..., :-k]).sum(axis=-1) / n
    return values.mean(axis=-1) / np.sqrt(variance / n)


def fixed_smoothing_p(series: list[np.ndarray], draws: int = 100_000) -> pd.Series:
    """Two-sided p-values against the simulated distribution of the statistic for independent normal values."""
    rng, null = np.random.default_rng(0), {}
    for n in {len(values) for values in series}:
        null[n] = np.abs(fixed_smoothing_t(rng.standard_normal((draws, n))))
    return pd.Series([(null[len(values)] >= abs(fixed_smoothing_t(values))).mean() for values in series])


def main() -> None:
    columns = ["model", "graph_variant", "horizon", "forecast_origin", "country", "mean", "actual"]
    run, tests = pd.read_parquet(RESULTS / "forecasts.parquet", columns=columns), pd.read_parquet(RESULTS / "tests.parquet")
    simple = pd.read_parquet(ROBUSTNESS / "simple_forecasts.parquet")
    retrained = pd.read_parquet(ROBUSTNESS / "graph_forecasts.parquet")
    losses = origin_losses(run, ["model"])
    primary = tests[tests.family == "primary"].reset_index(drop=True)

    print("== Intervals over the five trade graphs, and the smallest detectable difference for import_share (80% power, 5% level)")
    part = primary[(primary.comparator == CONTROL) & primary.graph_variant.isin(TRADE_GRAPHS)].copy()
    part["low"], part["high"] = interval(part)
    print(part.groupby(["model", "horizon"]).agg(low=("low", "min"), high=("high", "max")).round(3))
    share = part[part.graph_variant == "import_share"].set_index(["model", "horizon"])
    error = (share.loss_difference / share.dm_stat).abs()
    detectable = error * (stats.t.ppf(0.975, share.origins - 1) + stats.t.ppf(0.8, share.origins - 1))
    control = losses.xs(CONTROL, level="graph_variant").groupby(["model", "horizon"]).mean()
    print(pd.DataFrame({"low": share.low, "high": share.high, "detectable": detectable, "percent": 100 * detectable / control}).round(3))

    print("== import_share minus no links, for the seven added countries and the other 20")
    group = run.country.isin(ADDED).map({True: "added", False: "earlier"})
    split = origin_losses(run.assign(group=group), ["model", "group"]).groupby(level=[0, 1, 2, 3]).mean().unstack()
    print((split.import_share - split[CONTROL]).unstack("group").round(3))

    print("== Fixed-smoothing p-values for the primary tests")
    series = [(losses.loc[(r.model, r.horizon, r.graph_variant)] - losses.loc[(r.model, r.horizon, r.comparator)]).to_numpy() for r in primary.itertuples()]
    p = fixed_smoothing_p(series)
    weights = (primary.comparator == EQUAL_WEIGHTS) & primary.graph_variant.isin(TRADE_GRAPHS)
    print("smallest adjusted p, 78 tests:", round(_bh_monotone(p).min(), 3), "| 30 trade-against-equal tests:", _bh_monotone(p[weights]).nsmallest(5).round(3).tolist())

    print("== Seasonal forecast: MAE, and unadjusted p-value against each model without links")
    for version, frame in simple[simple.model == "seasonal"].groupby("setting"):
        own = origin_losses(frame, ["model"])
        for h in HORIZONS:
            value = own.loc[("seasonal", h, "none")]
            other = {m: losses.loc[(m, h, CONTROL if m in GRAPH_MODELS else "none")] for m in run.model.unique()}
            print(version, h, round(value.mean(), 3), "best other", min((round(v.mean(), 3), m) for m, v in other.items()),
                  {m: round(_dm_hln((value - v).to_numpy(), h + 1)[1], 3) for m, v in other.items()})

    print("== import_share against no links and equal weights in the retrained networks; adjusted over all 36 tests")
    again, rows = origin_losses(retrained, ["model", "setting"]), []
    for model in GRAPH_MODELS:
        for setting in retrained.setting.unique():
            for h in HORIZONS:
                loss = {g: again.loc[(model, setting, h, g)] for g in (CONTROL, EQUAL_WEIGHTS, "import_share")}
                for other in (CONTROL, EQUAL_WEIGHTS):
                    gap = (loss["import_share"] - loss[other]).to_numpy()
                    rows.append((model, setting, h, other, loss[other].mean(), gap.mean(), _dm_hln(gap, h + 1)[1], fixed_smoothing_p([gap])[0]))
    table = pd.DataFrame(rows, columns=["model", "setting", "h", "against", "mae", "difference", "p", "p_fixed"])
    table["p_adjusted"], table["p_fixed_adjusted"] = _bh_monotone(table.p), _bh_monotone(table.p_fixed)
    print(table.round(3).to_string())

    print("== Linear models")
    linear = origin_losses(simple[simple.model == "linear"], ["setting"])
    mean = linear.groupby(level=[0, 1, 2]).mean().unstack()
    p_equal = [_dm_hln((linear.loc[(s, h, "import_share")] - linear.loc[(s, h, EQUAL_WEIGHTS)]).to_numpy(), h + 1)[1] for s, h in mean.index]
    print("lower MAE than no links: import_share", (mean.import_share < mean[CONTROL]).sum(), "uniform", (mean.uniform < mean[CONTROL]).sum(), "of", len(mean),
          "| import_share below uniform", (mean.import_share < mean.uniform).sum(), "smallest p", round(min(p_equal), 3))

    print("== How different the graphs are")
    panel, off = load_panel(), ~np.eye(len(load_panel().countries), dtype=bool)
    print("share of links with trade:", round((panel.trade[:, off] > 0).mean(), 4))
    average = {g: np.stack([build(panel.trade[q], g, np.random.default_rng(0)) @ panel.cpi[q] for q in range(4, len(panel.quarters))]) for g in ("import_share", "uniform")}
    print("correlation of partner inflation, import shares and equal weights:", round(np.corrcoef(average["import_share"].ravel(), average["uniform"].ravel())[0, 1], 3))


if __name__ == "__main__":
    main()
