from __future__ import annotations

import pytest

from src.models.paper_tables import insert_tables

EMPTY = "Before\n\n<!-- table 1 -->\n<!-- end table 1 -->\n\nAfter\n"


def test_insert_fills_and_then_replaces_a_table():
    first = insert_tables(EMPTY, {1: "| a |"})
    assert first == "Before\n\n<!-- table 1 -->\n\n| a |\n\n<!-- end table 1 -->\n\nAfter\n"
    assert insert_tables(first, {1: "| a |"}) == first
    assert "| a |" not in insert_tables(first, {1: "| b |"})


def test_insert_refuses_a_missing_marker():
    with pytest.raises(ValueError, match="table 2"):
        insert_tables(EMPTY, {2: "| a |"})
