"""Quarterly panel as arrays: row = quarter, column = country."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from src.transform.common import V2_PROCESSED


@dataclass(frozen=True)
class Panel:
    quarters: list[str]
    countries: list[str]
    cpi: np.ndarray  # [quarter, country], year-over-year percent
    energy: np.ndarray  # [quarter, country], year-over-year percent
    trade: np.ndarray  # [quarter, exporter, importer], euros

    def index(self, quarter: str) -> int:
        return self.quarters.index(quarter)

    def copy(self) -> Panel:
        return replace(self, cpi=self.cpi.copy(), energy=self.energy.copy(), trade=self.trade.copy())


def load_panel() -> Panel:
    countries = json.loads((V2_PROCESSED / "countries.json").read_text())
    quarters = json.loads((V2_PROCESSED / "quarters.json").read_text())
    table = pd.read_csv(V2_PROCESSED / "quarterly_feature_panel.csv")

    def wide(column: str) -> np.ndarray:
        return table.pivot(index="quarter", columns="entity_id", values=column).loc[quarters, countries].to_numpy(float)

    trade = np.load(V2_PROCESSED / "adjacency_directed_trade_eur.npy").astype(float)
    return Panel(quarters, countries, wide("cpi_yoy"), wide("energy_cpi_yoy"), trade)
