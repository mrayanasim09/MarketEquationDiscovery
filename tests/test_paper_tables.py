from __future__ import annotations

import shutil

import numpy as np
import pandas as pd
import pytest

from paper.build import build_tex, build_word
from src.models import paper_tables
from src.models.paper_tables import (
    accuracy_table,
    detection,
    insert_tables,
    interval_table,
    links_tests,
    nested_table,
    nested_tests,
    power_table,
    simulation_table,
    spillover_table,
    split_table,
)
from src.models.v2_2.evaluate import origin_losses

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


def _cells(table: str, label: str) -> list[str]:
    line = next(line for line in table.splitlines() if line.startswith(f"| {label} |"))
    return [cell.strip() for cell in line.split("|")[2:-1]]


def test_interval_and_split_tables_give_the_right_model_sign_and_reference(monkeypatch):
    monkeypatch.setattr(paper_tables, "MODEL_ROWS", ["good", "bad"])
    monkeypatch.setattr(paper_tables, "FAMILIES", {"one": ["good", "bad"]})
    errors = {("good", "import_share"): 0.5, ("good", "uniform"): 0.8, ("good", "identity_no_trade"): 1.0,
              ("bad", "import_share"): 2.0, ("bad", "uniform"): 1.5, ("bad", "identity_no_trade"): 1.0}
    forecasts = pd.concat([_forecasts(errors).assign(country=c, seed="0") for c in "ab"])
    losses = origin_losses(forecasts, ["model"])
    primary = pd.DataFrame({"model": ["gcn"], "graph_variant": "import_share", "horizon": 1, "comparator": "uniform", "p_value_fixed_bh": 0.4})
    p_adjusted = links_tests(losses, primary)
    assert p_adjusted[("GCN", 1, "uniform")] == 0.4 and len(p_adjusted) == 13
    for reference, good, bad in (("identity_no_trade", "-0.50", "+1.00"), ("uniform", "-0.30", "+0.50")):
        table = interval_table(losses, reference, p_adjusted)
        assert all(cell.startswith(f"**{good}") for cell in _cells(table, "good")) and all(cell.startswith(f"**{bad}") for cell in _cells(table, "bad"))
        assert "**" not in interval_table(losses, reference, p_adjusted * 0 + 1)
    with pytest.raises(ValueError, match="different origins"):
        links_tests(losses.drop(("good", 1, "uniform", "29")), primary)
    # Both countries miss by the same amount, so all of the error is common.
    cells = _cells(split_table(forecasts), "bad")
    assert cells[:3] == ["+1.00"] * 3 and all(cell[1:] == "0.00" for cell in cells[3:])


def test_accuracy_table_uses_the_version_without_links_and_marks_the_lowest():
    forecasts = _forecasts({("seasonal", "none"): 1.0, ("gcn", "identity_no_trade"): 2.0, ("gcn", "import_share"): 0.1}).assign(country="a", seed="0")
    table = accuracy_table(forecasts)
    assert all(cell.startswith("**") and float(cell.strip("*")) == pytest.approx(1, abs=0.02) for cell in _cells(table, "Seasonal mean"))
    assert all(float(cell) == pytest.approx(2, abs=0.02) for cell in _cells(table, "GCN"))


def test_nested_tests_find_the_links_that_matter(monkeypatch):
    monkeypatch.setattr(paper_tables, "NESTED_ROWS", ["m"])
    rng, rows = np.random.default_rng(0), []
    for h in (1, 2, 4):
        for q in range(40):
            for country in "abcdef":
                signal = rng.normal()
                for graph, forecast in (("identity_no_trade", 0.0), ("import_share", signal), ("uniform", rng.normal())):
                    rows.append({"model": "m", "graph_variant": graph, "seed": "0", "horizon": h, "forecast_origin": f"{q:02d}", "country": country, "mean": forecast, "actual": signal})
    frame = pd.DataFrame(rows)
    tests = nested_tests(frame, frame.assign(setting="linear"))
    assert (tests[tests.graph_variant == "import_share"].p_value_bh < 0.01).all() and (tests[tests.graph_variant == "uniform"].p_value > 0.01).all()
    cells = _cells(nested_table(tests), "linear")
    assert all(cell.startswith("**0.0") for cell in cells[:3]) and all(float(cell) > 0.01 for cell in cells[3:])


def test_detection_counts_only_significant_gains():
    rng = np.random.default_rng(0)
    rows = [{"model": "gcn", "shock": "calm", "spillover": b, "panel": panel, "forecast_origin": q, "graph_variant": graph, "mae": level + rng.normal(scale=0.05)}
            for b, linked in ((0.0, 1.5), (0.6, 0.5)) for panel in range(4) for q in range(30)
            for graph, level in (("identity_no_trade", 1.0), ("uniform", 1.0), ("import_share", linked))]
    simulation = pd.DataFrame(rows)
    found = detection(simulation)
    assert found.loc[("gcn", "calm", 0.6, "identity_no_trade")].found == 1 and found.loc[("gcn", "calm", 0.0, "identity_no_trade")].found == 0
    assert found.loc[("gcn", "calm", 0.6, "uniform")].change == pytest.approx(-50, abs=2)
    everyone = pd.concat([simulation.assign(model=name, shock=shock) for shock in ("calm", "surge")
                          for name in ("gcn", "temporal_graph", "seasonal_gnar", "gcn_anchored", "temporal_graph_anchored", "attention_anchored")])
    everyone.loc[everyone.graph_variant == "uniform", "mae"] = everyone.loc[everyone.graph_variant == "import_share", "mae"].to_numpy()
    table = simulation_table(detection(everyone))
    assert _cells(table, "GCN, no links")[1].endswith("(100%)") and _cells(table, "GCN, equal weights")[1] == "+0.0 (0%)"


def test_power_table_repeats_only_the_relative_tests_for_other_own_lags():
    keys = [("mae", "identity_no_trade", "import_share"), ("mae without 2022-23", "identity_no_trade", "import_share"), ("relative", "identity_no_trade", "import_share"), ("relative", "uniform", "import_share"),
            ("clark_west", "identity_no_trade", "import_share"), ("clark_west", "identity_no_trade", "uniform"), ("regression", "identity_no_trade", "import_share"), ("placebo", "identity_no_trade", "import_share")]
    tests = pd.DataFrame([{"own": own, "test": test, "reference": reference, "tested": tested, "shock": shock, "spillover": b, "panel": panel, "found": panel == 0, "change": -2.0}
                          for own in (0.3, 0.05) for test, reference, tested in keys for shock in ("calm", "surge") for b in (0.0, 0.6) for panel in range(4)])
    lines = power_table(tests).splitlines()[2:]
    assert len(lines) == 8 + 2 and lines[-1].startswith("| Relative, against equal weights, own lag 0.05 | 25% |")


def test_spillover_table_shows_intervals_and_leaves_a_missing_placebo_empty():
    row = {"sample": "all", "periods": 62, "estimate": 0.3, "low": 0.02, "high": 0.58, "placebo": 0.0904, "placebo_one_sided": 0.04}
    table = spillover_table(pd.DataFrame([row, {**row, "sample": "difference", "placebo": np.nan}]), pd.DataFrame([{**row, "placebo": 0.0041}]))
    assert _cells(table, "Quarterly, all") == ["62", "0.30 [0.02, 0.58]", "0.09"]
    assert _cells(table, "Quarterly, difference")[-1] == "" and _cells(table, "Monthly, all")[-1] == "0.004"


PAPER = """---
title: A title
author:
  - name: Ada Example
    affiliation: Somewhere
    email: ada@example.org
    orcid: 0000-0000-0000-0000
date: 2026
abstract: Short.
keywords: [one]
---

**Table A1: An appendix table**

| a | b |
|:--|--:|
| x | 1 |

![A figure.](f.png)
"""


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="needs pandoc")
def test_the_build_places_appendix_table_titles():
    preamble = "pdftitle={},\npdfkeywords={},\n  hidelinks\n\\title{}\n\\author{}\n\\date{}\n\\begin{document}"
    assert "\\caption*{\\textbf{Table A1: An appendix table}}" in build_tex(PAPER, preamble)


def test_the_word_copy_names_the_author_and_numbers_the_figures():
    word = build_word(PAPER)
    assert "Ada Example, Somewhere, ada@example.org, ORCID 0000-0000-0000-0000" in word and "![Figure 1: A figure.](f.png)" in word
