"""Write Tables 1 and 4-12 of paper/manuscript.md from the saved runs.

Each table sits between `<!-- table N -->` and `<!-- end table N -->`. Running this
module replaces what is between the markers; `--check` only compares and exits 1 on
a difference.
"""
from __future__ import annotations

import re
import sys

import pandas as pd

from src.config import DATA_PROCESSED, ROOT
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
    compare,
    origin_losses,
)

PAPER = ROOT / "paper/manuscript.md"
PANEL = DATA_PROCESSED / "v2/quarterly_feature_panel.csv"
COUNTRIES = DATA_PROCESSED / "v2/countries.json"
HORIZONS = CONFIG["horizons"]
GRAPH_MODELS = CONFIG["models"]["graph"]
NAMES = {
    "constant": "Constant 2%", "arima": "ARIMA", "shrinkage_var": "Shrinkage VAR", "dynamic_factor": "Dynamic Factor", "ets": "ETS",
    "gcn": "GCN", "gradient_boosting": "Gradient Boosting", "lstm": "LSTM", "mlp": "MLP", "persistence": "Persistence",
    "ridge": "Ridge", "seasonal": "Seasonal mean", "tcn": "TCN", "temporal_graph": "Temporal Graph", "var": "VAR",
    "bvar": "Minnesota BVAR", "gvar": "Global VAR", "gcn_tuned": "Tuned GCN", "temporal_graph_tuned": "Tuned Temporal Graph",
}
TABLE_1_COUNTRIES = ["AUT", "DEU", "EST", "FRA", "GRC", "HUN", "ITA", "NLD"]


def _markdown(rows: list[list[str]], header: list[str]) -> str:
    align = [":---"] + ["---:"] * (len(header) - 1)
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, align, *rows])


def _bold_minimum(frame: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Format to three decimals, with each listed column's lowest value in bold. Exploding forecasts show as > 1,000."""
    out = frame.map(lambda value: f"{value:.3f}" if value < 1000 else "> 1,000")
    for column in columns:
        out.loc[frame[column].idxmin(), column] = f"**{out.loc[frame[column].idxmin(), column]}**"
    return out


def with_no_trade_graph(frame: pd.DataFrame) -> pd.DataFrame:
    """Model comparisons show each graph model with the no-trade graph."""
    return frame[~frame.model.isin(GRAPH_MODELS) | (frame.graph_variant == CONTROL)]


def _test_cell(test: pd.Series) -> str:
    """Difference in MAE with the adjusted p-value in brackets, in bold if significant."""
    text = f"{test.loss_difference:+.3f} ({test.p_value_bh:.2f})"
    return f"**{text}**" if test.p_value_bh < CONFIG["false_discovery_rate"] else text


def _differences(tests: pd.DataFrame, comparator: str) -> list[list[str]]:
    """One row per graph: difference in MAE, with the adjusted p-value in brackets."""
    primary = tests[(tests.family == "primary") & (tests.comparator == comparator)].set_index(["graph_variant", "model", "horizon"])
    graphs = [graph for graph in CONFIG["graph_variants"] if graph not in (CONTROL, comparator)]

    return [[f"`{graph}`", *(_test_cell(primary.loc[(graph, model, h)]) for model in GRAPH_MODELS for h in HORIZONS)] for graph in graphs]


def links_effect(losses: pd.Series, key: tuple) -> list[str]:
    """MAE without links, then the difference that import shares make, with its unadjusted p-value."""
    without, change = [], []
    for h in HORIZONS:
        control, linked = losses.loc[(*key, h, CONTROL)], losses.loc[(*key, h, "import_share")]
        test = compare(linked, control, h)
        without.append(f"{control.mean():.3f}")
        change.append(f"{test['loss_difference']:+.3f} ({test['p_value']:.2f})")
    return without + change


def robustness_tables(main_run: pd.DataFrame, retrained: pd.DataFrame, simple: pd.DataFrame) -> dict[int, str]:
    header = [*(f"No links h={h}" for h in HORIZONS), *(f"Links h={h}" for h in HORIZONS)]
    losses = origin_losses(pd.concat([main_run.assign(setting="benchmark"), retrained]), ["model", "setting"])
    short = {"temporal_graph": "Temporal", "scaled target, 100 steps": "both"}  # the full labels do not fit the page
    rows_9 = [[f"{short.get(model, NAMES[model])}, {short.get(setting, setting)}", *links_effect(losses, (model, setting))]
              for model in GRAPH_MODELS for setting in ["benchmark", *retrained.setting.unique()]]
    linear = simple[simple.model == "linear"]
    linear_losses = origin_losses(linear, ["setting"])
    rows_10 = [[setting, *links_effect(linear_losses, (setting,))] for setting in linear.setting.unique()]
    return {9: _markdown(rows_9, ["Network and training", *header]), 10: _markdown(rows_10, ["Linear model", *header])}


def extension_tables(forecasts: pd.DataFrame, tests: pd.DataFrame) -> dict[int, str]:
    """MAE of the Minnesota BVAR, the global VAR and the tuned networks, and the tests of their trade links."""
    graphs = {"none": "none", CONTROL: "no links", "import_share": "import shares", EQUAL_WEIGHTS: "equal weights"}
    order = [("bvar", "none"), *((model, graph) for model in ("gvar", *(f"{name}_tuned" for name in GRAPH_MODELS)) for graph in list(graphs)[1:])]
    mae = origin_losses(forecasts, ["model"]).groupby(["model", "graph_variant", "horizon"]).mean().unstack("horizon").loc[order, HORIZONS]
    rows_11 = [[NAMES[model], graphs[graph], *row] for (model, graph), row in zip(order, _bold_minimum(mae, HORIZONS).to_numpy().tolist(), strict=True)]
    links = tests[tests.family == "links"].set_index(["model", "comparator", "horizon"])
    rows_12 = [[NAMES[model], graphs[other], *(_test_cell(links.loc[(model, other, h)]) for h in HORIZONS)]
               for model in dict.fromkeys(model for model, _ in order[1:]) for other in (CONTROL, EQUAL_WEIGHTS)]
    horizons = [f"h={h}" for h in HORIZONS]
    return {11: _markdown(rows_11, ["Model", "Graph", *horizons]), 12: _markdown(rows_12, ["Model with import shares", "Compared with", *horizons])}


def build_tables(metrics: pd.DataFrame, tests: pd.DataFrame, panel: pd.DataFrame) -> dict[int, str]:
    by_model = with_no_trade_graph(metrics).groupby(["model", "metric", "horizon"]).value.mean().unstack(["metric", "horizon"])
    by_model = by_model.sort_values(("mae", 1))
    label = [f"{NAMES[model]} (no trade)" if model in GRAPH_MODELS else NAMES[model] for model in by_model.index]
    mae = metrics[metrics.model.isin(GRAPH_MODELS) & (metrics.metric == "mae")]
    by_graph = mae.groupby(["graph_variant", "model", "horizon"]).value.mean().unstack(["model", "horizon"])

    inflation = panel.dropna(subset="cpi_yoy")
    columns = ["size", "mean", "std", "min", "max"]
    by_country, pooled = inflation.groupby("entity_id").cpi_yoy.agg(columns), inflation.cpi_yoy.agg(columns)
    rows_1 = [[name, str(int(row["size"])), *(f"{row[key]:.2f}" for key in columns[1:])]
              for name, row in [*((c, by_country.loc[c]) for c in TABLE_1_COUNTRIES), (f"All {len(by_country)} countries, pooled", pooled)]]

    def headed(names: list[str]) -> list[str]:
        return [f"{name} h={h}" for name in names for h in HORIZONS]

    point = [(metric, h) for metric in ("mae", "rmse") for h in HORIZONS]
    rows_4 = _bold_minimum(by_model[point], point)
    graphs = [(model, h) for model in GRAPH_MODELS for h in HORIZONS]
    rows_5 = _bold_minimum(by_graph.loc[[CONTROL, *(g for g in CONFIG["graph_variants"] if g != CONTROL)], graphs], graphs)
    crps = [("crps", h) for h in HORIZONS]
    rows_8 = _bold_minimum(by_model[crps + [("interval_coverage_80", h) for h in HORIZONS]], crps)
    graph_header = ["Graph", *headed(["GCN", "Temporal"])]
    return {
        1: _markdown(rows_1, ["Country", "Quarters", "Mean", "Std. dev.", "Min", "Max"]),
        4: _markdown([[n, *r] for n, r in zip(label, rows_4.to_numpy().tolist(), strict=True)], ["Model", *headed(["MAE", "RMSE"])]),
        5: _markdown([[f"`{n}`", *r] for n, r in zip(rows_5.index, rows_5.to_numpy().tolist(), strict=True)], graph_header),
        6: _markdown(_differences(tests, CONTROL), graph_header),
        7: _markdown(_differences(tests, EQUAL_WEIGHTS), graph_header),
        8: _markdown([[n, *r] for n, r in zip(label, rows_8.to_numpy().tolist(), strict=True)], ["Model", *headed(["CRPS", "Cov-80"])]),
    }


def insert_tables(text: str, tables: dict[int, str]) -> str:
    for number, table in tables.items():
        pattern = rf"(<!-- table {number} -->\n).*?(<!-- end table {number} -->)"
        text, count = re.subn(pattern, lambda match, body=table: f"{match[1]}\n{body}\n\n{match[2]}", text, flags=re.S)
        if count != 1:
            raise ValueError(f"expected one marker pair for table {number}, found {count}")
    return text


def load_panel_table() -> pd.DataFrame:
    """The panel file also holds countries that the benchmark does not use."""
    panel = pd.read_csv(PANEL)
    return panel[panel.entity_id.isin(pd.read_json(COUNTRIES)[0])]


def main(argv: list[str]) -> int:
    tables = build_tables(load(BENCHMARK, "metrics"), load(BENCHMARK, "tests"), load_panel_table())
    tables |= robustness_tables(load(BENCHMARK, "forecasts", FORECAST_COLUMNS), load(ROBUSTNESS, "graph_forecasts"), load(ROBUSTNESS, "simple_forecasts"))
    tables |= extension_tables(load(EXTENSIONS, "forecasts"), load(EXTENSIONS, "tests"))
    current = PAPER.read_text()
    updated = insert_tables(current, tables)
    if "--check" in argv:
        print("Paper tables match the results." if updated == current else "Paper tables differ from the results.")
        return int(updated != current)
    PAPER.write_text(updated)
    print(f"Wrote tables {', '.join(map(str, tables))} to {PAPER}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
