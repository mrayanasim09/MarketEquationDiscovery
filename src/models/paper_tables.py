"""Write Tables 1-9 and A1-A4 of paper/manuscript.md from the saved runs.

Each table sits between `<!-- table N -->` and `<!-- end table N -->`. Running this
module replaces what is between the markers; `--check` only compares and exits 1 on
a difference.
"""
from __future__ import annotations

import re
import sys

import numpy as np
import pandas as pd

from src.config import DATA_PROCESSED, ROOT
from src.models.results import (
    BENCHMARK,
    EXTENSIONS,
    FOLLOWUP,
    FORECAST_COLUMNS,
    POWER,
    ROBUSTNESS,
    SIMULATION,
    load,
)
from src.models.v2_2.config import CONFIG
from src.models.v2_2.evaluate import (
    CONTROL,
    EQUAL_WEIGHTS,
    adjust,
    clark_west,
    comparisons,
    fixed_interval,
    fixed_smoothing_p,
    origin_losses,
    paired_tests,
    split_error,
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
    "gcn_anchored": "Anchored GCN", "temporal_graph_anchored": "Anchored Temporal Graph", "attention_anchored": "Anchored attention",
    "seasonal_gnar": "Seasonal network AR",
    "average_ar": "AR with EU average",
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


def _test_cell(test: pd.Series) -> str:
    """Difference in MAE with the adjusted fixed-smoothing p-value in brackets, in bold if significant."""
    return _bold(f"{test.loss_difference:+.3f} ({test.p_value_fixed_bh:.2f})", test.p_value_fixed_bh)


def _differences(tests: pd.DataFrame, comparator: str) -> list[list[str]]:
    """One row per graph: difference in MAE, with the adjusted p-value in brackets."""
    primary = tests[(tests.family == "primary") & (tests.comparator == comparator)].set_index(["graph_variant", "model", "horizon"])
    graphs = [graph for graph in CONFIG["graph_variants"] if graph not in (CONTROL, comparator)]

    return [[f"`{graph}`", *(_test_cell(primary.loc[(graph, model, h)]) for model in GRAPH_MODELS for h in HORIZONS)] for graph in graphs]


def specifications() -> pd.DataFrame:
    """Every model that runs with import shares, equal weights and no links. The column model holds its row label."""
    main = load(BENCHMARK, "forecasts", FORECAST_COLUMNS)
    retrained, extended, followup = load(ROBUSTNESS, "graph_forecasts"), load(EXTENSIONS, "forecasts"), load(FOLLOWUP, "forecasts")
    short = {"scaled target, 100 steps": "both changes"}
    frames = [main[main.model == name].assign(model=NAMES[name]) for name in GRAPH_MODELS]
    frames += [part.assign(model=f"{NAMES[name]}, {short.get(setting, setting)}") for (name, setting), part in retrained.groupby(["model", "setting"], sort=False)]
    frames += [part.assign(model=NAMES[name]) for run in (extended, followup) for name, part in run.groupby("model", sort=False)]
    every = pd.concat([frame[FORECAST_COLUMNS] for frame in frames])
    return every[every.graph_variant.isin([CONTROL, "import_share", EQUAL_WEIGHTS])]


NETWORK_ROWS = [f"{name}{setting}" for name in ("GCN", "Temporal Graph") for setting in ("", ", scaled target", ", 100 steps", ", both changes")]
MODEL_ROWS = [*NETWORK_ROWS, "Tuned GCN", "Tuned Temporal Graph", "Anchored GCN", "Anchored Temporal Graph", "Anchored attention", "Global VAR", "Seasonal network AR"]
# Each family was planned together and is adjusted together. The benchmark networks belong to the 78 primary tests.
FAMILIES = {
    "retrained": [row for row in NETWORK_ROWS if "," in row],
    "extensions": ["Tuned GCN", "Tuned Temporal Graph", "Global VAR"],
    "follow-up": ["Anchored GCN", "Anchored Temporal Graph", "Anchored attention", "Seasonal network AR"],
}


def _difference(losses: pd.Series, model: str, h: int, reference: str) -> np.ndarray:
    linked, other = losses.loc[(model, h, "import_share")], losses.loc[(model, h, reference)]
    if not linked.index.equals(other.index):
        raise ValueError(f"{model} at h={h}: import shares and {reference} cover different origins")
    return (linked - other).to_numpy()


def links_tests(losses: pd.Series, primary: pd.DataFrame) -> pd.Series:
    """Adjusted fixed-smoothing p-values of import shares by model, horizon and comparator."""
    ours = primary[primary.graph_variant == "import_share"]
    parts = [pd.Series(ours.p_value_fixed_bh.to_numpy(), index=pd.MultiIndex.from_arrays([ours.model.map(NAMES), ours.horizon, ours.comparator]))]
    for models in FAMILIES.values():
        p = pd.Series({(model, h, reference): fixed_smoothing_p(_difference(losses, model, h, reference))
                       for model in models for h in HORIZONS for reference in (CONTROL, EQUAL_WEIGHTS)})
        parts.append(adjust(p))
    return pd.concat(parts)


def _bold(text: str, p_adjusted: float) -> str:
    return f"**{text}**" if p_adjusted < CONFIG["false_discovery_rate"] else text


def interval_table(losses: pd.Series, reference: str, p_adjusted: pd.Series) -> str:
    """Change in MAE with import shares and its 95% fixed-smoothing interval, in bold if significant within its family."""
    def cell(model: str, h: int) -> str:
        difference = _difference(losses, model, h, reference)
        low, high = fixed_interval(difference)
        return _bold(f"{difference.mean():+.2f} [{low:.2f}, {high:.2f}]", p_adjusted[(model, h, reference)])
    return _markdown([[model, *(cell(model, h) for h in HORIZONS)] for model in MODEL_ROWS], ["Model", *(f"h={h}" for h in HORIZONS)])


def split_table(forecasts: pd.DataFrame) -> str:
    """Change in the common and in the relative part of the error from links, and of the relative part from trade weights."""
    common, relative = (origin_losses(part, ["model"]) for part in split_error(forecasts))

    def cell(losses: pd.Series, model: str, h: int, reference: str) -> str:
        return f"{_difference(losses, model, h, reference).mean():+.2f}"
    parts = [("Common", common, CONTROL), ("Relative", relative, CONTROL), ("Weights", relative, EQUAL_WEIGHTS)]
    return _markdown([[model, *(cell(losses, model, h, reference) for _, losses, reference in parts for h in HORIZONS)] for model in MODEL_ROWS],
                     ["Model", *(f"{name} {h}" for name, *_ in parts for h in HORIZONS)])


def nested_tests(forecasts: pd.DataFrame, linear: pd.DataFrame) -> pd.DataFrame:
    """Clark-West tests of every model with links against the same model without, adjusted together."""
    every = pd.concat([forecasts, linear.assign(model=linear.setting)[FORECAST_COLUMNS]])
    groups = dict(list(every.groupby(["model", "horizon", "graph_variant"], sort=False)))
    result = pd.DataFrame([
        {"model": model, "horizon": h, "graph_variant": graph, "p_value": clark_west(groups[(model, h, graph)], groups[(model, h, CONTROL)])[1]}
        for model in [*NESTED_ROWS, *linear.setting.unique()] for h in HORIZONS for graph in ("import_share", EQUAL_WEIGHTS)
    ])
    return result.assign(p_value_bh=adjust(result.p_value))


NESTED_ROWS = ["GCN", "Temporal Graph", *MODEL_ROWS[len(NETWORK_ROWS):]]


def nested_table(tests: pd.DataFrame) -> str:
    """Unadjusted p-values, in bold if the adjusted one is significant."""
    cells = tests.assign(cell=[_bold(f"{test.p_value:.3f}", test.p_value_bh) for test in tests.itertuples()])
    wide = cells.pivot(index="model", columns=["graph_variant", "horizon"], values="cell").loc[tests.model.unique()]
    order = [(graph, h) for graph in ("import_share", EQUAL_WEIGHTS) for h in HORIZONS]
    return _markdown([[model, *row] for model, row in zip(wide.index, wide[order].to_numpy().tolist(), strict=True)],
                     ["Model", *(f"{name} h={h}" for name in ("Import", "Equal") for h in HORIZONS)])


def detection(simulation: pd.DataFrame) -> pd.DataFrame:
    """For each design, model and control: the mean change in MAE from import shares and how often it is a significant gain."""
    wide = simulation.pivot(index=["model", "shock", "spillover", "panel", "forecast_origin"], columns="graph_variant", values="mae")
    result = []
    for (model, shock, spillover, _), part in wide.groupby(level=[0, 1, 2, 3]):
        for reference in (CONTROL, EQUAL_WEIGHTS):
            difference = (part["import_share"] - part[reference]).to_numpy()
            gain = 100 * difference.mean() / part[reference].mean()
            result.append((model, shock, spillover, reference, gain, difference.mean() < 0 and fixed_smoothing_p(difference) < 0.05))
    names = ["model", "shock", "spillover", "reference"]
    return pd.DataFrame(result, columns=[*names, "change", "found"]).groupby(names).mean()


def simulation_table(found: pd.DataFrame) -> str:
    """Two rows per model: import shares against no links, then against equal weights."""
    order = ["seasonal_gnar", *GRAPH_MODELS, *(f"{name}_anchored" for name in (*GRAPH_MODELS, "attention"))]
    designs = [(shock, spillover) for shock in ("calm", "surge") for spillover in sorted(found.index.unique("spillover"))]
    rows = [[f"{NAMES[model]}, {label}", *(f"{row.change:+.1f} ({100 * row.found:.0f}%)" for row in (found.loc[(model, *design, reference)] for design in designs))]
            for model in order for reference, label in ((CONTROL, "no links"), (EQUAL_WEIGHTS, "equal weights"))]
    return _markdown(rows, ["Model", *(f"{shock.capitalize()} b={spillover:g}" for shock, spillover in designs)])


def power_table(tests: pd.DataFrame) -> str:
    """How often each test finds the spillover when the model tested is the one that made the panels."""
    labels = {("mae", "import_share", CONTROL): "MAE, against no links", ("mae without 2022-23", "import_share", CONTROL): "MAE without 2022-23, against no links",
              ("relative", "import_share", CONTROL): "Relative, against no links",
              ("relative", "import_share", EQUAL_WEIGHTS): "Relative, against equal weights",
              ("clark_west", "import_share", CONTROL): "Clark-West, import shares", ("clark_west", "uniform", CONTROL): "Clark-West, equal weights", ("regression", "import_share", CONTROL): "In-sample regression, clustered errors", ("placebo", "import_share", CONTROL): "In-sample regression, placebo"}
    found = tests.groupby(["own", "test", "tested", "reference", "shock", "spillover"])[["change", "found"]].mean()
    designs = [(shock, spillover) for shock in ("calm", "surge") for spillover in sorted(tests.spillover.unique())]
    rows = [[label if own == tests.own.max() else f"{label}, own lag {own:g}", *(f"{100 * found.found[(own, *key, *design)]:.0f}%" for design in designs)] for own in sorted(tests.own.unique(), reverse=True)
            for key, label in labels.items() if own == tests.own.max() or key[0] == "relative"]
    return _markdown(rows, ["Test", *(f"{shock.capitalize()} b={spillover:g}" for shock, spillover in designs)])


def spillover_table(estimates: pd.DataFrame, monthly: pd.DataFrame) -> str:
    number = lambda value: "" if np.isnan(value) else f"{value:.3f}" if value < 0.01 else f"{value:.2f}"  # noqa: E731
    rows = [[f"{label}{row.sample}", str(row.periods), f"{row.estimate:.2f} [{row.low:.2f}, {row.high:.2f}]", number(row.placebo)]
            for label, table in (("Quarterly, ", estimates), ("Monthly, ", monthly)) for row in table.itertuples()]
    return _markdown(rows, ["Sample", "Periods", "Spillover", "Placebo p"])


def linear_table(simple: pd.DataFrame) -> str:
    """MAE of each linear model without links, and the change with import shares, with its unadjusted p-value."""
    linear = simple[simple.model == "linear"]
    losses, rows = origin_losses(linear, ["setting"]), []
    for setting in linear.setting.unique():
        differences = [_difference(losses, setting, h, CONTROL) for h in HORIZONS]
        rows.append([setting, *(f"{losses.loc[(setting, h, CONTROL)].mean():.3f}" for h in HORIZONS),
                     *(f"{difference.mean():+.3f} ({fixed_smoothing_p(difference):.2f})" for difference in differences)])
    return _markdown(rows, ["Linear model", *(f"No links h={h}" for h in HORIZONS), *(f"Links h={h}" for h in HORIZONS)])


def accuracy_table(forecasts: pd.DataFrame) -> str:
    """MAE, the MAE at the median origin and RMSE. Models that can use links are shown without them."""
    shown = forecasts[forecasts.graph_variant.isin(["none", CONTROL])]
    error = shown.assign(error=(shown["mean"] - shown.actual).abs(), square=(shown["mean"] - shown.actual) ** 2)
    by_origin = error.groupby(["model", "horizon", "forecast_origin"]).error.mean()
    keys = ["model", "horizon"]
    columns = {
        "MAE": by_origin.groupby(keys).mean(), "Median": by_origin.groupby(keys).median(),
        "RMSE": np.sqrt(error.groupby([*keys, "seed"]).square.mean()).groupby(keys).mean(),
    }
    wide = pd.concat(columns, axis=1).unstack("horizon").sort_values(("MAE", 1))
    order = [(name, h) for name in columns for h in HORIZONS]
    body, names = _bold_minimum(wide[order], order), NAMES | {"seasonal_gnar": "Seasonal AR(1)"}  # what it is without links
    return _markdown([[names[model], *row] for model, row in zip(body.index, body.to_numpy().tolist(), strict=True)], ["Model", *(f"{name} {h}" for name, h in order)])


def data_table(panel: pd.DataFrame) -> str:
    inflation = panel.dropna(subset="cpi_yoy")
    columns = ["size", "mean", "std", "min", "max"]
    by_country, pooled = inflation.groupby("entity_id").cpi_yoy.agg(columns), inflation.cpi_yoy.agg(columns)
    rows = [[name, str(int(row["size"])), *(f"{row[key]:.2f}" for key in columns[1:])]
            for name, row in [*((c, by_country.loc[c]) for c in TABLE_1_COUNTRIES), (f"All {len(by_country)} countries, pooled", pooled)]]
    return _markdown(rows, ["Country", "Quarters", "Mean", "Std. dev.", "Min", "Max"])


def graph_tables(metrics: pd.DataFrame, tests: pd.DataFrame) -> dict[str, str]:
    """The appendix tables with all eight graphs."""
    mae = metrics[metrics.model.isin(GRAPH_MODELS) & (metrics.metric == "mae")]
    order = [(model, h) for model in GRAPH_MODELS for h in HORIZONS]
    by_graph = mae.groupby(["graph_variant", "model", "horizon"]).value.mean().unstack(["model", "horizon"])
    body = _bold_minimum(by_graph.loc[[CONTROL, *(g for g in CONFIG["graph_variants"] if g != CONTROL)], order], order)
    header = ["Graph", *(f"{name} h={h}" for name in ("GCN", "Temporal") for h in HORIZONS)]
    return {
        "A1": _markdown([[f"`{n}`", *r] for n, r in zip(body.index, body.to_numpy().tolist(), strict=True)], header),
        "A2": _markdown(_differences(tests, CONTROL), header),
        "A3": _markdown(_differences(tests, EQUAL_WEIGHTS), header),
    }


def insert_tables(text: str, tables: dict[int | str, str]) -> str:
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


def all_tables() -> dict[int | str, str]:
    simple = load(ROBUSTNESS, "simple_forecasts")
    linear, specs = simple[simple.model == "linear"], specifications()
    losses = origin_losses(specs, ["model"])
    main_run = load(BENCHMARK, "forecasts", FORECAST_COLUMNS)
    primary = paired_tests(main_run, pairs=[pair for pair in comparisons() if pair[0] == "primary"])
    p_adjusted = links_tests(losses, primary)
    runs = [main_run, *(load(folder, "forecasts", FORECAST_COLUMNS) for folder in (EXTENSIONS, FOLLOWUP, POWER))]
    return {
        1: data_table(load_panel_table()), 2: accuracy_table(pd.concat(runs)),
        3: interval_table(losses, CONTROL, p_adjusted), 4: interval_table(losses, EQUAL_WEIGHTS, p_adjusted), 5: split_table(specs),
        6: nested_table(nested_tests(specs, linear)), 7: simulation_table(detection(load(SIMULATION, "simulation"))),
        8: power_table(load(POWER, "tests")), 9: spillover_table(load(POWER, "estimates"), load(POWER, "monthly")),
        **graph_tables(load(BENCHMARK, "metrics"), primary), "A4": linear_table(simple),
    }


def main(argv: list[str]) -> int:
    tables = all_tables()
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
