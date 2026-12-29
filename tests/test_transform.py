from __future__ import annotations

import pandas as pd
import pytest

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
