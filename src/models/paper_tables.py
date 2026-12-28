"""Write Tables 1 and 4-7 of paper/manuscript.md from the saved results.

Each table sits between `<!-- table N -->` and `<!-- end table N -->`. Running this
module replaces what is between the markers; `--check` only compares and exits 1 on
a difference.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

from src.models.storage_v2_1 import RESULTS

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper/manuscript.md"
SAMPLES = ROOT / "data/processed/v2/forecast_samples.csv"
GRAPH_MODELS = ["gcn", "temporal_graph"]
CONTROL = "identity_no_trade"
NAMES = {
    "arima": "ARIMA", "bvar": "BVAR", "dynamic_factor": "Dynamic Factor", "ets": "ETS", "gcn": "GCN",
    "gradient_boosting": "Gradient Boosting", "lstm": "LSTM", "mlp": "MLP", "persistence": "Persistence",
    "ridge": "Ridge", "tcn": "TCN", "temporal_graph": "Temporal Graph", "var": "VAR",
}
TABLE_1_COUNTRIES = ["AUT", "DEU", "EST", "FRA", "GRC", "HUN", "ITA", "NLD"]
SEED_COUNT_ROWS = [
    ("gcn", CONTROL, 1, "ridge"), ("gcn", "import_dependence", 1, "ridge"), ("gcn", "directed_trade", 1, "ridge"),
    ("gcn", CONTROL, 2, "ridge"), ("gcn", CONTROL, 4, "ridge"),
    ("temporal_graph", CONTROL, 1, "lstm"), ("temporal_graph", CONTROL, 2, "lstm"),
    ("gcn", CONTROL, 1, "arima"), ("gcn", CONTROL, 2, "arima"), ("temporal_graph", CONTROL, 4, "arima"),
]


def _markdown(rows: list[list[str]], header: list[str], text_columns: int) -> str:
    align = [":---"] * text_columns + ["---:"] * (len(header) - text_columns)
    return "\n".join("| " + " | ".join(row) + " |" for row in [header, align, *rows])


def _bold_minimum(frame: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Format to three decimals, with each listed column's lowest value in bold."""
    out = frame.map(lambda value: f"{value:.3f}")
    for column in columns:
        out.loc[frame[column].idxmin(), column] = f"**{out.loc[frame[column].idxmin(), column]}**"
    return out


def significant_seeds(dm_tests: pd.DataFrame) -> pd.Series:
    """Seeds in which the graph model has the lower loss with adjusted p < 0.05."""
    wins = (dm_tests.p_value_bh < 0.05) & (dm_tests.loss_difference < 0)
    return wins.groupby([dm_tests[key] for key in ("model", "graph_variant", "horizon", "comparator")]).sum()


def build_tables(metrics: pd.DataFrame, dm_tests: pd.DataFrame, samples: pd.DataFrame) -> dict[int, str]:
    is_graph = metrics.model.isin(GRAPH_MODELS)
    by_model = metrics[~is_graph | (metrics.graph_variant == CONTROL)].groupby(["model", "metric", "horizon"]).value.mean().unstack(["metric", "horizon"])
    by_model = by_model.sort_values(("mae", 1))
    by_graph = metrics[is_graph].groupby(["graph_variant", "metric", "horizon"]).value.mean().unstack(["metric", "horizon"]).sort_values(("mae", 1))
    label = [f"{NAMES[model]} (no-trade)" if model in GRAPH_MODELS else NAMES[model] for model in by_model.index]

    # Horizons share targets, so count each country-quarter once.
    targets = samples.drop_duplicates(["country", "target_quarter"])
    cpi = targets.groupby("country").target_cpi_yoy.agg(["size", "mean", "std", "min", "max"])
    pooled = targets.target_cpi_yoy.agg(["size", "mean", "std", "min", "max"])
    rows_1 = [[name, str(int(row["size"])), *(f"{row[key]:.2f}" for key in ("mean", "std", "min", "max"))]
              for name, row in [*((c, cpi.loc[c]) for c in TABLE_1_COUNTRIES), ("All 20 countries, pooled", pooled)]]

    point = [("mae", h) for h in (1, 2, 4)] + [("rmse", h) for h in (1, 2, 4)]
    rows_4 = _bold_minimum(by_model[point], point)
    ablation = [("mae", h) for h in (1, 2, 4)] + [("crps", h) for h in (1, 2, 4)]
    rows_5 = _bold_minimum(by_graph[ablation], ablation)
    crps = [("crps", h) for h in (1, 2, 4)]
    rows_6 = _bold_minimum(by_model[crps + [("interval_coverage_80", h) for h in (1, 2, 4)]], crps)

    seeds, wins = dm_tests.seed.nunique(), significant_seeds(dm_tests)
    rows_7 = [[NAMES[model], f"`{graph}`", str(h), NAMES[other], f"{wins[(model, graph, h, other)]}/{seeds}"]
              for model, graph, h, other in SEED_COUNT_ROWS]

    def headed(names: list[str]) -> list[str]:
        return [f"{name} h={h}" for name in names for h in (1, 2, 4)]

    return {
        1: _markdown(rows_1, ["Country", "Quarters", "Mean", "Std. dev.", "Min", "Max"], 1),
        4: _markdown([[n, *r] for n, r in zip(label, rows_4.to_numpy().tolist(), strict=True)], ["Model", *headed(["MAE", "RMSE"])], 1),
        5: _markdown([[f"`{n}`", *r] for n, r in zip(rows_5.index, rows_5.to_numpy().tolist(), strict=True)], ["Graph", *headed(["MAE", "CRPS"])], 1),
        6: _markdown([[n, *r] for n, r in zip(label, rows_6.to_numpy().tolist(), strict=True)], ["Model", *headed(["CRPS", "Cov-80"])], 1),
        7: _markdown(rows_7, ["Graph model", "Graph", "h", "Comparator", "Significant seeds"], 4),
    }


def insert_tables(text: str, tables: dict[int, str]) -> str:
    for number, table in tables.items():
        pattern = rf"(<!-- table {number} -->\n).*?(<!-- end table {number} -->)"
        text, count = re.subn(pattern, lambda match, body=table: f"{match[1]}\n{body}\n\n{match[2]}", text, flags=re.S)
        if count != 1:
            raise ValueError(f"expected one marker pair for table {number}, found {count}")
    return text


def main(argv: list[str]) -> int:
    tables = build_tables(pd.read_parquet(RESULTS / "metrics.parquet"), pd.read_parquet(RESULTS / "dm_tests.parquet"), pd.read_csv(SAMPLES))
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
