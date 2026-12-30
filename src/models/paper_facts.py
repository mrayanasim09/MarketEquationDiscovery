"""Print the numbers that the paper quotes in its text and its tables do not show."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.models.paper_tables import (
    FAMILIES,
    GRAPH_MODELS,
    HORIZONS,
    MODEL_ROWS,
    NAMES,
    detection,
    links_tests,
    nested_tests,
    specifications,
)
from src.models.results import (
    BENCHMARK,
    EXTENSIONS,
    FOLLOWUP,
    FORECAST_COLUMNS,
    ROBUSTNESS,
    SIMULATION,
    load,
)
from src.models.v2_2.evaluate import (
    CONTROL,
    EQUAL_WEIGHTS,
    adjust,
    comparisons,
    fixed_smoothing_p,
    origin_losses,
    paired_tests,
    split_error,
)
from src.models.v2_2.extensions import comparisons as extension_comparisons
from src.models.v2_2.graphs import build
from src.models.v2_2.panel import load_panel

SURGE = [f"{year}Q{quarter}" for year in (2022, 2023) for quarter in range(1, 5)]


def graph_facts() -> None:
    print("== Section 3: how different the graphs are")
    panel = load_panel()
    off = ~np.eye(len(panel.countries), dtype=bool)
    print("share of links above zero", round((panel.trade[:, off] > 0).mean(), 4))
    quarters = range(4, len(panel.quarters))
    averages = {g: np.stack([build(panel.trade[q], g, np.random.default_rng(0)) @ panel.cpi[q] for q in quarters]) for g in ("import_share", EQUAL_WEIGHTS)}
    linked, equal = averages["import_share"], averages[EQUAL_WEIGHTS]

    def within(x: np.ndarray) -> np.ndarray:
        return x - x.mean(axis=1, keepdims=True)
    print("correlation pooled", round(np.corrcoef(linked.ravel(), equal.ravel())[0, 1], 3), "within quarter", round(np.corrcoef(within(linked).ravel(), within(equal).ravel())[0, 1], 3))
    own = panel.cpi[4:]
    print("within-quarter sd: partners", round(within(linked).std(), 3), "own", round(within(own).std(), 3))
    values = np.linalg.eigvalsh(np.corrcoef(own.T))
    print("first principal component", round(values[-1] / values.sum(), 3), "| highest mean inflation before 2021Q4", round(own[: panel.index("2021Q4") - 4].mean(axis=1).max(), 2), "overall", round(own.mean(axis=1).max(), 2))


def main() -> None:
    graph_facts()
    run, specs = load(BENCHMARK, "forecasts", FORECAST_COLUMNS), specifications()
    extended = load(EXTENSIONS, "forecasts", FORECAST_COLUMNS)
    everything = pd.concat([run, extended, load(FOLLOWUP, "forecasts", FORECAST_COLUMNS)])
    losses, by_name = origin_losses(specs, ["model"]), origin_losses(everything, ["model"])

    print("== Section 5.1: models without links against simple ones, unadjusted")
    versions = [*((name, CONTROL) for name in [*GRAPH_MODELS, "seasonal_gnar"]), ("seasonal_gnar", "import_share"), ("seasonal", "none")]
    for name, graph in versions:
        for other in ("persistence", "arima", "seasonal"):
            if name != other:
                gaps = [(by_name.loc[(name, h, graph)] - by_name.loc[(other, h, "none")]).to_numpy() for h in HORIZONS]
                print(name, graph, "minus", other, [(round(gap.mean(), 3), round(fixed_smoothing_p(gap), 3)) for gap in gaps])
    secondary = paired_tests(run, pairs=[pair for pair in comparisons() if pair[0] == "secondary"])
    rivals = paired_tests(pd.concat([run, extended]), pairs=[pair for pair in extension_comparisons() if pair[0] == "rivals"])
    for name, tests in (("secondary", secondary), ("rivals", rivals)):
        print(name, len(tests), "smallest adjusted p", round(tests.p_value_fixed_bh.min(), 3))

    print("== Section 5.2: import shares in all specifications")
    primary = paired_tests(run, pairs=[pair for pair in comparisons() if pair[0] == "primary"])
    p_adjusted = links_tests(losses, primary)
    for reference in (CONTROL, EQUAL_WEIGHTS):
        gaps = pd.Series({(m, h): losses.loc[(m, h, "import_share")].mean() - losses.loc[(m, h, reference)].mean() for m in MODEL_ROWS for h in HORIZONS})
        p = p_adjusted[p_adjusted.index.get_level_values(2) == reference]
        print(reference, "higher error in", (gaps > 0).sum(), "of", len(gaps), "| smallest adjusted p", round(p.min(), 3), "| lower:", gaps[gaps < 0].round(3).to_dict())
    for name, models in FAMILIES.items():
        print("family", name, "smallest adjusted p", round(p_adjusted[p_adjusted.index.get_level_values(0).isin(models)].min(), 3))

    print("== Section 5.3: common and relative error")
    for part_name, part in zip(("common", "relative"), split_error(specs), strict=True):
        split = origin_losses(part, ["model"])
        for reference in (CONTROL, EQUAL_WEIGHTS):
            gaps = pd.DataFrame([{"model": m, "h": h, "gap": (d := (split.loc[(m, h, "import_share")] - split.loc[(m, h, reference)]).to_numpy()).mean(),
                                  "percent": 100 * d.mean() / split.loc[(m, h, reference)].mean(), "p": fixed_smoothing_p(d)} for m in MODEL_ROWS for h in HORIZONS])
            print(part_name, "against", reference, "higher in", (gaps.gap > 0).sum(), "of", len(gaps), "| smallest p", round(gaps.p.min(), 3), "adjusted", round(adjust(gaps.p).min(), 3))
            print(gaps[gaps.model.isin(["GCN", "Temporal Graph", "Global VAR", "Seasonal network AR"])].round(3).to_string(index=False))
    means = specs.groupby(["model", "graph_variant", "horizon", "forecast_origin"])["mean"].mean()
    known = pd.Series(load_panel().cpi.mean(axis=1), index=load_panel().quarters).shift(1)
    for model in ("GCN", "Temporal Graph", "Anchored GCN", "Seasonal network AR"):
        for graph in (CONTROL, "import_share"):
            series = [means.loc[(model, graph, h)] for h in HORIZONS]
            print(model, graph, "slope on known mean inflation", [round(np.polyfit(known[s.index], s, 1)[0], 2) for s in series], "highest mean forecast", [round(s.max(), 1) for s in series])

    print("== Section 5.3: origins 2022Q1-2023Q4 against the rest")
    for model in MODEL_ROWS:
        gaps = [losses.loc[(model, h, "import_share")] - losses.loc[(model, h, CONTROL)] for h in HORIZONS]
        print(model, "surge", [round(g[g.index.isin(SURGE)].mean(), 2) for g in gaps], "other", [round(g[~g.index.isin(SURGE)].mean(), 3) for g in gaps])

    common = origin_losses(split_error(specs)[0], ["model"])
    gaps = {(m, h): common.loc[(m, h, "import_share")] - common.loc[(m, h, CONTROL)] for m in MODEL_ROWS for h in HORIZONS}
    print("more than half of the common increase from the surge in", sum(g[g.index.isin(SURGE)].sum() > g.sum() / 2 for g in gaps.values()), "of", len(gaps))

    print("== Section 5.4: Clark-West")
    simple = load(ROBUSTNESS, "simple_forecasts")
    nested = nested_tests(specs, simple[simple.model == "linear"])
    print(len(nested), "tests, smallest adjusted p", round(nested.p_value_bh.min(), 3), "| unadjusted below 0.05:", (nested.p_value < 0.05).sum(), "below 0.10:", nested[nested.p_value < 0.1].groupby("graph_variant").size().to_dict())

    print("== Other")
    ensemble = specs.groupby(["model", "graph_variant", "horizon", "forecast_origin", "country"])[["mean", "actual"]].mean()
    print("seed ensembles", (ensemble["mean"] - ensemble.actual).abs().groupby(level=[0, 1, 2]).mean().loc[[NAMES[m] for m in GRAPH_MODELS]].unstack().round(3).to_dict("index"))
    print("RMSE", (specs.assign(e=(specs["mean"] - specs.actual) ** 2).groupby(["model", "graph_variant", "horizon"]).e.mean() ** 0.5).unstack("graph_variant").loc[MODEL_ROWS].round(3).to_string())
    country = specs.assign(e=(specs["mean"] - specs.actual).abs()).groupby(["model", "horizon", "country", "graph_variant"]).e.mean().unstack()
    print("countries of 27 with a lower MAE with import shares\n", (country.import_share < country[CONTROL]).groupby(level=[0, 1]).sum().unstack().loc[MODEL_ROWS].to_string())

    print("== Section 5.5: simulation\n", detection(load(SIMULATION, "simulation")).round(3).to_string())


if __name__ == "__main__":
    main()
