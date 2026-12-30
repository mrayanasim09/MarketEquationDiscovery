from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src.transform import aggregate_quarterly, build_graph
from src.transform.create_features import yoy_from_complete


def _panel(quarters: list[str]) -> pd.DataFrame:
    return pd.DataFrame({"entity_id": "AUT", "quarter": quarters, "index": [100.0 + i for i in range(len(quarters))], "complete": True})


def test_year_on_year_change_compares_the_same_quarter():
    result = yoy_from_complete(_panel(["2020Q1", "2020Q2", "2020Q3", "2020Q4", "2021Q1"]), "index", "complete")
    assert result.isna().tolist() == [True] * 4 + [False]
    assert result.iloc[-1] == pytest.approx(4.0)


def test_year_on_year_change_is_missing_across_a_gap():
    result = yoy_from_complete(_panel(["2020Q1", "2020Q2", "2020Q4", "2021Q1", "2021Q2"]), "index", "complete")
    assert result.isna().all()


def test_a_quarter_counts_only_with_all_three_months(tmp_path, monkeypatch):
    """Country C00 lacks one price month and one trade month in 2020Q1, and 2020Q3 has one month so far."""
    countries, months = [f"C{i:02d}" for i in range(20)], [f"2020-{m:02d}" for m in range(1, 8)]
    source = {"source_identifier": "s", "source_release_date": "2026-01-01", "retrieved_at": "2026-01-02"}
    prices = [{"entity_id": c, "observation_date": f"{m}-01", "variable": v, "value": 100.0, **source}
              for c in countries for m in months for v in aggregate_quarterly.REQUIRED_VARIABLES if (c, m) != ("C00", "2020-02")]
    trade = [{"exporter": a, "importer": b, "observation_period": m, "trade_value": 2.0, **source}
             for a in countries for b in countries if a != b for m in months if (a, b, m) != ("C00", "C01", "2020-02")]
    pd.DataFrame(prices).to_csv(tmp_path / "prices.csv", index=False)
    pd.DataFrame(trade).to_csv(tmp_path / "trade.csv", index=False)
    for module in (aggregate_quarterly, build_graph):
        for name, value in vars(module).copy().items():
            if name.endswith("_FILE"):
                monkeypatch.setattr(module, name, tmp_path / value.name)
        monkeypatch.setattr(module, "TRADE_FILE", tmp_path / "trade.csv")
        monkeypatch.setattr(module, "require_validated_raw", lambda: None)
        monkeypatch.setattr(module, "ensure_output_dir", lambda: None)
    monkeypatch.setattr(aggregate_quarterly, "MACRO_FILE", tmp_path / "prices.csv")

    aggregate_quarterly.main()
    index = pd.read_csv(tmp_path / "quarterly_hicp_panel.csv").set_index(["entity_id", "quarter"]).hicp_all_items_quarterly_average
    assert index.isna().groupby("quarter").sum().to_dict() == {"2020Q1": 1, "2020Q2": 0, "2020Q3": 20}
    build_graph.main()
    assert json.loads((tmp_path / "quarters.json").read_text()) == ["2020Q1", "2020Q2"]
    links = np.load(tmp_path / "adjacency_directed_trade_eur.npy")
    assert links.shape == (2, 20, 20) and links[0, 0, 1] == 0 and links[1, 0, 1] == links[0, 1, 0] == 6

    pd.DataFrame([row for row in trade if "C19" not in (row["exporter"], row["importer"])]).to_csv(tmp_path / "trade.csv", index=False)
    with pytest.raises(ValueError, match="C19"):
        aggregate_quarterly.main()
