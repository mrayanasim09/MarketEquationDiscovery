"""Neighbour weights. Row i holds the weights country i places on other countries.

Rows sum to 1 and the diagonal is 0: a country's own inputs have separate weights
in the models. All graphs but export_share and undirected use import weights.
"""
from __future__ import annotations

import numpy as np

from src.models.v2_2.config import CONFIG

GRAPH_VARIANTS = tuple(CONFIG["graph_variants"])


def row_normalize(a: np.ndarray) -> np.ndarray:
    """Divide each row by its sum; a row of zeros stays zero."""
    total = a.sum(axis=1, keepdims=True)
    return a / np.where(total > 0, total, 1.0)


def build(trade: np.ndarray, variant: str, rng: np.random.Generator, top_k: int = 5) -> np.ndarray:
    """Turn a [exporter, importer] matrix in euros into neighbour weights."""
    n = len(trade)
    imports = trade.T  # row i: what country i buys, by supplier
    if variant == "import_share":
        out = imports.copy()
    elif variant == "export_share":
        out = trade.copy()
    elif variant == "undirected":
        out = trade + imports
    elif variant == "log_trade":
        out = np.log1p(imports)
    elif variant == "top_k_incoming":
        smallest_kept = np.sort(imports, axis=1)[:, [-top_k]]
        out = np.where(imports >= smallest_kept, imports, 0.0)
    elif variant == "degree_preserving_random":
        out = np.zeros_like(trade)
        links = imports > 0
        out[links] = rng.permutation(imports[links])
    elif variant == "uniform":
        out = np.ones((n, n))
    elif variant == "identity_no_trade":
        out = np.zeros((n, n))
    else:
        raise ValueError(f"unknown graph variant: {variant}")
    np.fill_diagonal(out, 0.0)
    return row_normalize(out)
