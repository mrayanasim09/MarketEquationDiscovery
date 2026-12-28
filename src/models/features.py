"""Origin-safe feature and sequence construction; never writes processed data."""
from __future__ import annotations

from typing import cast

import numpy as np
import pandas as pd

from src.models.graphs.factory import build as build_graph


def feature_sequence(panel:pd.DataFrame,country:str,end_quarter:pd.Period,k:int=4)->np.ndarray:
    subset=panel[(panel.entity_id==country)&(panel.period<=end_quarter)].sort_values("period").tail(k)
    if len(subset)!=k or subset[["cpi_yoy","energy_cpi_yoy"]].isna().any().any(): raise ValueError("incomplete permitted sequence")
    return subset[["cpi_yoy","energy_cpi_yoy"]].to_numpy(float)

def volatility(panel:pd.DataFrame,country:str,end_quarter:pd.Period,k:int=4)->float:
    subset=panel[(panel.entity_id==country)&(panel.period<=end_quarter)].sort_values("period").tail(k)["cpi_yoy"]
    if len(subset)!=k: raise ValueError("incomplete permitted volatility history")
    return float(subset.std(ddof=0))


def quarter(value: object) -> pd.Period:
    return cast(pd.Period, pd.Period(str(value), freq="Q"))


def standardize(train: np.ndarray, values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    scale = train.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    return (train - mean) / scale, (values - mean) / scale, np.stack([mean, scale])


def tabular_features(rows: pd.DataFrame, panel: pd.DataFrame, countries: list[str], qidx: dict[str, int], adjacency: np.ndarray) -> np.ndarray:
    """Features available at each sample's persisted macro/trade input quarter only."""
    values = []
    for row in rows.to_dict("records"):
        country = str(row["country"])
        macro_quarter = cast(pd.Period, row["macro_feature_quarter"])
        history = feature_sequence(panel, country, macro_quarter, 4)
        graph = adjacency[qidx[str(row["trade_graph_quarter"])]]
        node = countries.index(country)
        values.append([
            history[-1, 0], history[-1, 1], volatility(panel, country, macro_quarter, 4),
            float(graph[node].sum()), float(graph[:, node].sum()),
        ])
    return np.asarray(values, dtype=float)


def sequence_eligible_rows(rows: pd.DataFrame, panel: pd.DataFrame) -> pd.DataFrame:
    """Exclude labels lacking a published four-quarter input history; never fill it."""
    keep = []
    for index, row in rows.iterrows():
        try:
            feature_sequence(panel, row.country, row.macro_feature_quarter, 4)
            keep.append(index)
        except ValueError:
            continue
    result = rows.loc[keep].copy()
    if result.empty:
        raise ValueError("no training rows have a complete permitted four-quarter feature history")
    return result


def sequence_features(rows: pd.DataFrame, panel: pd.DataFrame) -> np.ndarray:
    return np.stack([
        feature_sequence(panel, str(row["country"]), cast(pd.Period, row["macro_feature_quarter"]), 4)
        for row in rows.to_dict("records")
    ])


def history_matrix(panel: pd.DataFrame, countries: list[str], end: pd.Period) -> np.ndarray:
    subset = panel[panel.period <= end].pivot(index="period", columns="entity_id", values="cpi_yoy").reindex(columns=countries).dropna()
    return subset.to_numpy(dtype=float)


def graph_panels(rows: pd.DataFrame, panel: pd.DataFrame, countries: list[str], qidx: dict[str, int], adjacency: np.ndarray, variant: str, seed: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """One complete node panel per historical origin, using only its persisted lagged inputs."""
    output = []
    for origin, group in rows.groupby("origin_quarter", sort=True):
        group = group.set_index("country").reindex(countries)
        if group.target_cpi_yoy.isna().any():
            raise ValueError(f"incomplete country panel at training origin {origin}")
        graph_quarter = group.trade_graph_quarter.iloc[0]
        # Static GCN uses the persisted contemporaneously permitted node inputs.
        x = group[["cpi_yoy_input", "energy_cpi_yoy_input"]].to_numpy(dtype=float)
        a = build_graph(adjacency[qidx[str(graph_quarter)]], variant, np.random.default_rng(seed + qidx[str(graph_quarter)]))
        output.append((x, a, group.target_cpi_yoy.to_numpy(dtype=float)))
    return output
