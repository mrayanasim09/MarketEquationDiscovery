"""Seeding and the training loop for the neural models."""
from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn


def seed_everything(seed:int)->dict:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    return {"seed":seed,"python_seed":seed,"numpy_seed":seed,"torch_seed":seed}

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
