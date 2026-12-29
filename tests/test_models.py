import torch

from src.models.neural import (
    MLP,
    SequenceLSTM,
    TemporalConvNet,
)


# ── MLP ──────────────────────────────────────────────────────────────────────
def test_mlp_forward_shape():
    model = MLP(input_dim=10, hidden_dim=16)
    x = torch.randn(5, 10)       # batch of 5 with 10 features
    out = model(x)
    assert out.shape == (5,), f"MLP output shape was {out.shape}, expected (5,)"


def test_mlp_no_nan():
    model = MLP(input_dim=8, hidden_dim=16)
    x = torch.randn(4, 8)
    out = model(x)
    assert not torch.isnan(out).any(), "MLP output contains NaN"


# ── SequenceLSTM ──────────────────────────────────────────────────────────────
def test_lstm_forward_shape():
    model = SequenceLSTM(input_dim=6, hidden_dim=16)
    x = torch.randn(4, 4, 6)    # [batch=4, seq_len=4, features=6]
    out = model(x)
    assert out.shape == (4,), f"LSTM output shape was {out.shape}, expected (4,)"


def test_lstm_no_nan():
    model = SequenceLSTM(input_dim=6, hidden_dim=16)
    x = torch.randn(3, 4, 6)
    out = model(x)
    assert not torch.isnan(out).any(), "LSTM output contains NaN"


# ── TemporalConvNet ───────────────────────────────────────────────────────────
def test_tcn_forward_shape():
    model = TemporalConvNet(input_dim=6, hidden_dim=16)
    x = torch.randn(4, 4, 6)    # [batch=4, seq_len=4, features=6]
    out = model(x)
    assert out.shape == (4,), f"TCN output shape was {out.shape}, expected (4,)"


def test_tcn_no_nan():
    model = TemporalConvNet(input_dim=6, hidden_dim=16)
    x = torch.randn(3, 4, 6)
    out = model(x)
    assert not torch.isnan(out).any(), "TCN output contains NaN"
