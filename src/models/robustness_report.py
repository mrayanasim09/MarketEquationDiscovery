"""Print the numbers that Sections 5 and 6 of the paper quote in the text and the tables do not show."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from src.models.paper_tables import GRAPH_MODELS, HORIZONS
from src.models.results import (
    BENCHMARK,
    EXTENSIONS,
    FORECAST_COLUMNS,
    ROBUSTNESS,
    load,
)
from src.models.v2_2.config import CONFIG
from src.models.v2_2.evaluate import (
    CONTROL,
    EQUAL_WEIGHTS,
    adjust,
    compare,
    interval,
    origin_losses,
)
from src.models.v2_2.graphs import build
from src.models.v2_2.panel import load_panel

ADDED = ["ESP", "POL", "PRT", "ROU", "SVK", "SVN", "SWE"]  # not in the 20-country run
TRADE_GRAPHS = [g for g in CONFIG["graph_variants"] if g not in (CONTROL, EQUAL_WEIGHTS, "degree_preserving_random")]


def main() -> None:
    run, tests = load(BENCHMARK, "forecasts", FORECAST_COLUMNS), load(BENCHMARK, "tests")
    simple, retrained = load(ROBUSTNESS, "simple_forecasts"), load(ROBUSTNESS, "graph_forecasts")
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
    split = origin_losses(run.assign(group=group)[run.model.isin(GRAPH_MODELS)], ["model", "group"]).groupby(level=[0, 1, 2, 3]).mean().unstack()
    print((split.import_share - split[CONTROL]).unstack("group").round(3))

    print("== Fixed-smoothing p-values for the primary tests")
    p = pd.Series([compare(losses.loc[(r.model, r.horizon, r.graph_variant)], losses.loc[(r.model, r.horizon, r.comparator)], r.horizon)["p_value_fixed"] for r in primary.itertuples()])
    weights = (primary.comparator == EQUAL_WEIGHTS) & primary.graph_variant.isin(TRADE_GRAPHS)
    print("smallest adjusted p, 78 tests:", round(adjust(p).min(), 3), "| 30 trade-against-equal tests:", adjust(p[weights]).nsmallest(5).round(3).tolist())

    print("== Seasonal forecast: MAE, and unadjusted p-value against each model without links")
    for version, frame in simple[simple.model == "seasonal"].groupby("setting"):
        own = origin_losses(frame, ["model"])
        for h in HORIZONS:
            value = own.loc[("seasonal", h, "none")]
            other = {m: losses.loc[(m, h, CONTROL if m in GRAPH_MODELS else "none")] for m in run.model.unique()}
            print(version, h, round(value.mean(), 3), "best other", min((round(v.mean(), 3), m) for m, v in other.items()),
                  {m: round(compare(value, v, h)["p_value"], 3) for m, v in other.items()})

    print("== import_share against no links and equal weights in the retrained networks; adjusted over all 36 tests")
    again, rows = origin_losses(retrained, ["model", "setting"]), []
    for model in GRAPH_MODELS:
        for setting in retrained.setting.unique():
            for h in HORIZONS:
                loss = {g: again.loc[(model, setting, h, g)] for g in (CONTROL, EQUAL_WEIGHTS, "import_share")}
                for other in (CONTROL, EQUAL_WEIGHTS):
                    rows.append({"model": model, "setting": setting, "h": h, "against": other, "mae": loss[other].mean(), **compare(loss["import_share"], loss[other], h)})
    table = pd.DataFrame(rows)
    table["p_adjusted"], table["p_fixed_adjusted"] = adjust(table.p_value), adjust(table.p_value_fixed)
    print(table.round(3).to_string())

    print("== Linear models")
    linear = origin_losses(simple[simple.model == "linear"], ["setting"])
    mean = linear.groupby(level=[0, 1, 2]).mean().unstack()
    p_equal = [compare(linear.loc[(s, h, "import_share")], linear.loc[(s, h, EQUAL_WEIGHTS)], h)["p_value"] for s, h in mean.index]
    print("lower MAE than no links: import_share", (mean.import_share < mean[CONTROL]).sum(), "uniform", (mean.uniform < mean[CONTROL]).sum(), "of", len(mean),
          "| import_share below uniform", (mean.import_share < mean.uniform).sum(), "smallest p", round(min(p_equal), 3))

    print("== How different the graphs are")
    panel = load_panel()
    off = ~np.eye(len(panel.countries), dtype=bool)
    print("share of links with trade:", round((panel.trade[:, off] > 0).mean(), 4))
    average = {g: np.stack([build(panel.trade[q], g, np.random.default_rng(0)) @ panel.cpi[q] for q in range(4, len(panel.quarters))]) for g in ("import_share", "uniform")}
    print("correlation of partner inflation, import shares and equal weights:", round(np.corrcoef(average["import_share"].ravel(), average["uniform"].ravel())[0, 1], 3))

    extension_report(run, tests, load(EXTENSIONS, "forecasts"), load(EXTENSIONS, "tests"))


def extension_report(run: pd.DataFrame, tests: pd.DataFrame, new: pd.DataFrame, new_tests: pd.DataFrame) -> None:
    """The Minnesota BVAR, the global VAR and the tuned networks, as docs/research_protocol_v2_3_extensions.md asks."""
    columns = ["model", "graph_variant", "horizon", "comparator", "loss_difference", "p_value", "p_value_bh", "p_value_fixed_bh"]
    print("== Trade links in the global VAR and the tuned networks")
    links = new_tests[new_tests.family == "links"].copy()
    links["low"], links["high"] = interval(links)
    print(links[[*columns, "low", "high"]].round(3).to_string())
    print("== Benchmark networks against the BVAR and the global VAR")
    rivals = new_tests[new_tests.family == "rivals"]
    print("significant:", (rivals.p_value_bh < 0.05).sum(), "of", len(rivals), "| fixed smoothing:", (rivals.p_value_fixed_bh < 0.05).sum())
    print(rivals.groupby(["model", "comparator", "horizon"]).loss_difference.agg(["min", "max"]).round(3).to_string())
    print(rivals[rivals.p_value_bh < 0.05][columns].round(3).to_string())
    secondary = tests[tests.family == "secondary"]
    together = adjust(pd.concat([rivals.p_value, secondary.p_value], keys=["rivals", "secondary"])) < 0.05
    print("adjusted together, significant rivals:", together["rivals"].sum(), "secondary:", together["secondary"].sum(), "instead of", (secondary.p_value_bh < 0.05).sum())
    print("== Fits: failed, largest single error, chosen settings")
    print(new.assign(error=(new["mean"] - new.actual).abs()).groupby(["model", "graph_variant", "horizon"]).agg(failed=("fallback", "sum"), largest=("error", "max")).round(1).to_string())
    chosen = new.drop_duplicates(["model", "graph_variant", "horizon", "forecast_origin"])
    print(chosen.groupby(["model", "graph_variant"]).setting.value_counts(normalize=True).groupby(level=[0, 1]).head(3).round(2).to_string())


if __name__ == "__main__":
    main()
