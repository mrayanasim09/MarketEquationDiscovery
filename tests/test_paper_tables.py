from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.models.paper_tables import extension_tables, insert_tables, links_effect
from src.models.v2_2.evaluate import origin_losses, paired_tests
from src.models.v2_2.extensions import comparisons

EMPTY = "Before\n\n<!-- table 1 -->\n<!-- end table 1 -->\n\nAfter\n"


def test_insert_fills_and_then_replaces_a_table():
    first = insert_tables(EMPTY, {1: "| a |"})
    assert first == "Before\n\n<!-- table 1 -->\n\n| a |\n\n<!-- end table 1 -->\n\nAfter\n"
    assert insert_tables(first, {1: "| a |"}) == first
    assert "| a |" not in insert_tables(first, {1: "| b |"})


def test_insert_refuses_a_missing_marker():
    with pytest.raises(ValueError, match="table 2"):
        insert_tables(EMPTY, {2: "| a |"})


def _forecasts(errors: dict[tuple[str, str], float]) -> pd.DataFrame:
    """Forecasts that miss an outcome of 0 by about the given error at 30 origins."""
    noise = np.random.default_rng(0)
    return pd.DataFrame([
        {"model": model, "graph_variant": graph, "horizon": h, "forecast_origin": f"{q:02d}", "mean": error + noise.normal(scale=0.01), "actual": 0.0}
        for (model, graph), error in errors.items() for h in (1, 2, 4) for q in range(30)
    ])


def test_links_effect_is_positive_when_links_raise_the_error():
    losses = origin_losses(_forecasts({("gcn", "identity_no_trade"): 1.0, ("gcn", "import_share"): 1.5}), ["model"])
    without, change = links_effect(losses, ("gcn",))[::3]
    assert float(without) == pytest.approx(1, abs=0.01)
    assert float(change.split()[0]) == pytest.approx(0.5, abs=0.02) and change.startswith("+") and change.endswith("(0.00)")


def test_extension_tables_put_each_error_and_test_in_its_own_row():
    errors = {version: 1.0 for _, *both in comparisons() for version in both}
    errors |= {("gvar", "import_share"): 0.5, ("gcn_tuned", "import_share"): 2.0, ("bvar", "none"): 3.0}
    forecasts = _forecasts(errors)
    tables = extension_tables(forecasts[forecasts.model.isin(["bvar", "gvar", "gcn_tuned", "temporal_graph_tuned"])], paired_tests(forecasts, pairs=comparisons()))

    def row(table: int, first: str, second: str) -> tuple[list[str], np.ndarray]:
        line = next(line for line in tables[table].splitlines() if f"| {first} | {second} |" in line)
        cells = [cell.strip() for cell in line.split("|")[3:-1]]
        return cells, np.array([float(cell.strip("*").split()[0]) for cell in cells])

    for table, first, second, value, bold in (
        (11, "Minnesota BVAR", "none", 3.0, False), (11, "Global VAR", "import shares", 0.5, True), (11, "Tuned GCN", "equal weights", 1.0, False),
        (12, "Global VAR", "no links", -0.5, True), (12, "Tuned GCN", "equal weights", 1.0, True),
    ):
        cells, numbers = row(table, first, second)
        np.testing.assert_allclose(numbers, value, atol=0.02)
        assert all(cell.startswith("**") == bold for cell in cells)
