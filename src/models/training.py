"""Strict rolling-origin eligibility and reproducibility metadata."""
from __future__ import annotations

import random

import numpy as np
import pandas as pd
import torch
from torch import nn


def seed_everything(seed:int)->dict:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    return {"seed":seed,"python_seed":seed,"numpy_seed":seed,"torch_seed":seed}

def quarterly_step_count(input_quarter: pd.Period, target_quarter: pd.Period) -> int:
    """Return the positive number of quarterly periods from permitted input to target."""
    if not input_quarter.freqstr.startswith("Q") or not target_quarter.freqstr.startswith("Q"):
        raise ValueError("quarterly_step_count requires quarterly Period values")
    steps = target_quarter.ordinal - input_quarter.ordinal
    if steps <= 0:
        raise ValueError("target quarter must be strictly after the input quarter")
    return int(steps)


def eligible_training(samples:pd.DataFrame,horizon:int,origin:pd.Period)->pd.DataFrame:
    out=samples[(samples.horizon_quarters==horizon)&(samples.target_quarter.map(lambda x:pd.Period(x,freq="Q"))<=origin)].copy()
    if out.empty: raise ValueError("no labels available at this forecast origin")
    return out


def fit_neural(model: nn.Module, x: np.ndarray, y: np.ndarray, epochs: int, learning_rate: float) -> nn.Module:
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    tx, ty = torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    for _ in range(epochs):
        optimizer.zero_grad()
        loss = torch.mean((model(tx) - ty) ** 2)
        loss.backward()
        optimizer.step()
    return model.eval()


def fit_graph_neural(model: nn.Module, panels: list[tuple[np.ndarray, np.ndarray, np.ndarray]], epochs: int, learning_rate: float, temporal: bool) -> nn.Module:
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    for _ in range(epochs):
        optimizer.zero_grad()
        losses = []
        for x, a, y in panels:
            tx, ta, ty = (torch.tensor(item, dtype=torch.float32) for item in (x, a, y))
            prediction = model(tx, ta) if temporal else model(tx, ta)
            losses.append(torch.mean((prediction - ty) ** 2))
        torch.stack(losses).mean().backward()
        optimizer.step()
    return model.eval()
