"""The neural models without a graph."""
from __future__ import annotations

import torch
from torch import nn


class MLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class SequenceLSTM(nn.Module):
    """Consumes [batch, k, features] histories ending at the allowed t-1 quarter."""
    def __init__(self,input_dim:int,hidden_dim:int):
        super().__init__(); self.lstm=nn.LSTM(input_dim,hidden_dim,batch_first=True); self.head=nn.Linear(hidden_dim,1)
    def forward(self,x:torch.Tensor)->torch.Tensor:
        return self.head(self.lstm(x)[0][:,-1]).squeeze(-1)

class TemporalConvNet(nn.Module):
    """Causal temporal convolution over the same lagged feature sequence as LSTM."""
    def __init__(self,input_dim:int,hidden_dim:int):
        super().__init__(); self.net=nn.Sequential(nn.Conv1d(input_dim,hidden_dim,2),nn.ReLU(),nn.Conv1d(hidden_dim,hidden_dim,2),nn.ReLU()); self.head=nn.Linear(hidden_dim,1)
    def forward(self,x:torch.Tensor)->torch.Tensor:
        h=self.net(x.transpose(1,2)); return self.head(h[:,:,-1]).squeeze(-1)
