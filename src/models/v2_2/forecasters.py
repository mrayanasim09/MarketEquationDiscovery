"""Every model behind one call: forecast(name, panel, horizon, t).

At origin t all models see data up to quarter t-1 and forecast quarter t+horizon.
"""
from __future__ import annotations

import logging
import warnings

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.api import VAR
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.statespace.dynamic_factor import DynamicFactor
from torch import nn

from src.models.neural import MLP, SequenceLSTM, TemporalConvNet
from src.models.training import fit_neural, seed_everything
from src.models.v2_2.config import CONFIG
from src.models.v2_2.graphs import build
from src.models.v2_2.panel import Panel

LOG = logging.getLogger(__name__)
LOOKBACK = 4
SEASONAL = ("all years", "last five years", "scaled to 2% a year")  # the benchmark uses the first; robustness.py uses all three
MAX_ITERATIONS = 1000  # the statsmodels default of 50 is too few for the dynamic factor model
PARAMETERS = CONFIG["parameters"]
GROUP = {name: group for group, names in CONFIG["models"].items() for name in names}


class GCN(nn.Module):
    """One graph convolution with separate weights for a country and its neighbours."""

    def __init__(self, inputs: int, hidden: int):
        super().__init__()
        self.own = nn.Linear(inputs, hidden)
        self.neighbours = nn.Linear(inputs, hidden, bias=False)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        # x [origin, quarter, country, input]; only the latest quarter is used.
        x, graph = x[:, -1], graph[:, -1]
        return self.head(torch.relu(self.own(x) + graph @ self.neighbours(x))).squeeze(-1)


class TemporalGraph(nn.Module):
    """The same convolution in each quarter, then an LSTM over quarters."""

    def __init__(self, inputs: int, hidden: int):
        super().__init__()
        self.own = nn.Linear(inputs, hidden)
        self.neighbours = nn.Linear(inputs, hidden, bias=False)
        self.lstm = nn.LSTM(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor, graph: torch.Tensor) -> torch.Tensor:
        h = torch.relu(self.own(x) + graph @ self.neighbours(x))
        origins, quarters, countries, hidden = h.shape
        h = h.transpose(1, 2).reshape(origins * countries, quarters, hidden)
        return self.head(self.lstm(h)[0][:, -1]).reshape(origins, countries)


def training_origins(panel: Panel, horizon: int, t: int) -> list[int]:
    """Origins whose outcome was known at t and whose inputs are complete."""
    complete = np.isfinite(panel.cpi).all(axis=1) & np.isfinite(panel.energy).all(axis=1)
    return [s for s in range(LOOKBACK, t - horizon) if complete[s - LOOKBACK:s].all()]


def _sequences(panel: Panel, origins: list[int]) -> np.ndarray:
    """[origin, quarter, country, (inflation, energy inflation)]"""
    both = np.stack([panel.cpi, panel.energy], axis=-1)
    return np.stack([both[s - LOOKBACK:s] for s in origins])


def _tabular(panel: Panel, origins: list[int]) -> np.ndarray:
    """[origin, country, (inflation, energy, volatility, exports, imports)]"""
    return np.stack([
        np.column_stack([
            panel.cpi[s - 1], panel.energy[s - 1], panel.cpi[s - LOOKBACK:s].std(axis=0),
            panel.trade[s - 1].sum(axis=1), panel.trade[s - 1].sum(axis=0),
        ])
        for s in origins
    ])


def _standardise(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = train.reshape(-1, train.shape[-1])
    mean, scale = flat.mean(axis=0), flat.std(axis=0)
    scale = np.where(scale > 0, scale, 1.0)
    return (train - mean) / scale, (test - mean) / scale


def ridge_fit_predict(x: np.ndarray, y: np.ndarray, x_new: np.ndarray, penalty: float) -> np.ndarray:
    """Ridge regression on standardised inputs with an unpenalised intercept."""
    z, z_new = _standardise(x, x_new)
    slopes = np.linalg.solve(z.T @ z + penalty * np.eye(z.shape[1]), z.T @ (y - y.mean()))
    return y.mean() + z_new @ slopes


def shrinkage_var_forecast(history: np.ndarray, steps: int, penalty: float) -> np.ndarray:
    """First-order VAR with ridge-penalised slopes and an unpenalised intercept."""
    x, y = history[:-1], history[1:]
    centre_x, centre_y = x.mean(axis=0), y.mean(axis=0)
    x, y = x - centre_x, y - centre_y
    slopes = np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)
    state = history[-1]
    for _ in range(steps):
        state = centre_y + (state - centre_x) @ slopes
    return state


def seasonal_forecast(index: np.ndarray, h: int, t: int, version: str = SEASONAL[0]) -> np.ndarray:
    """Year-over-year inflation in t+h: known price changes, then each country's average change for that season."""
    log = np.log(index[:t])
    quarters = np.arange(1, t)
    changes = np.diff(log, axis=0)
    if version == "last five years":
        quarters, changes = quarters[-20:], changes[-20:]
    season = np.stack([changes[quarters % 4 == k].mean(axis=0) for k in range(4)])
    if version == "scaled to 2% a year":
        season += (np.log(1.02) - season.sum(axis=0)) / 4
    for q in range(t, t + h + 1):
        log = np.vstack([log, log[-1] + season[q % 4]])
    return 100 * (np.exp(log[t + h] - log[t + h - 4]) - 1)


def _finished(fit):
    """statsmodels only warns when the optimiser stops early; here that counts as a failed fit."""
    if not fit.mle_retvals["converged"]:
        raise RuntimeError("the fit stopped before it converged")
    return fit


def _arima(series: np.ndarray, steps: int) -> float:
    fits = [ARIMA(series, order=(p, 0, 0)).fit(method_kwargs={"maxiter": MAX_ITERATIONS}) for p in range(1, PARAMETERS["arima"]["max_lags"] + 1)]
    finished = [fit for fit in fits if fit.mle_retvals["converged"]]  # none left raises, which counts as a failed fit
    return float(min(finished, key=lambda fit: fit.aic).forecast(steps)[-1])


def _ets(series: np.ndarray, steps: int) -> float:
    fit = ETSModel(series, error="add", trend=None, seasonal=None).fit(disp=False, maxiter=MAX_ITERATIONS)
    return float(_finished(fit).forecast(steps)[-1])


def _dynamic_factor(history: np.ndarray, steps: int) -> np.ndarray:
    # The statsmodels model has no constant, so it is fitted to standardised series.
    mean, scale = history.mean(axis=0), history.std(axis=0)
    series, options = (history - mean) / scale, {"k_factors": 1, "factor_order": 1, "error_order": 0}
    # Default starting values can be non-stationary, which makes the constrained fit refuse to start.
    start = np.array(DynamicFactor(series, enforce_stationarity=False, **options).start_params)
    start[-1] = np.clip(start[-1], -0.95, 0.95)  # the last parameter is the factor's autoregression
    fit = _finished(DynamicFactor(series, **options).fit(start_params=start, disp=False, maxiter=MAX_ITERATIONS))
    return mean + scale * np.asarray(fit.forecast(steps))[-1]


def _classical(name: str, history: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Forecast each country; where a fit fails, use the last value and flag it."""
    last = history[-1]
    failed = np.zeros(len(last), dtype=bool)
    if name == "constant":
        return np.full(len(last), PARAMETERS["constant"]["value"]), failed
    if name == "persistence":
        return last.copy(), failed

    def attempt(fit, *args) -> np.ndarray | float | None:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                value = fit(*args)
        except Exception as error:  # statsmodels raises many types; every failure is flagged
            LOG.warning("%s failed: %s", name, error)
            return None
        return value if np.isfinite(value).all() else None

    if name in ("arima", "ets"):
        fit = _arima if name == "arima" else _ets
        values = [attempt(fit, history[:, i], steps) for i in range(len(last))]
        failed = np.array([value is None for value in values])
        return np.array([previous if value is None else value for value, previous in zip(values, last, strict=True)]), failed
    fits = {
        "var": lambda: VAR(history).fit(PARAMETERS["var"]["lags"], trend="c").forecast(history[-1:], steps)[-1],
        "shrinkage_var": lambda: shrinkage_var_forecast(history, steps, PARAMETERS["shrinkage_var"]["penalty"]),
        "dynamic_factor": lambda: _dynamic_factor(history, steps),
    }
    value = attempt(fits[name])
    return (last.copy(), ~failed) if value is None else (value, failed)


def _fit_graph(model: nn.Module, x: np.ndarray, graph: np.ndarray, y: np.ndarray, steps: int) -> nn.Module:
    tensors = [torch.tensor(item, dtype=torch.float32) for item in (x, graph, y)]
    optimizer = torch.optim.Adam(model.parameters(), lr=PARAMETERS["network"]["learning_rate"])
    for _ in range(steps):
        optimizer.zero_grad()
        torch.mean((model(*tensors[:2]) - tensors[2]) ** 2).backward()
        optimizer.step()
    return model


def _predict(model: nn.Module, *inputs: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        return model(*(torch.tensor(item, dtype=torch.float32) for item in inputs)).numpy().astype(float)


def forecast(name: str, panel: Panel, horizon: int, t: int, seed: int | None = None, variant: str = "none",
             train_panel: Panel | None = None, scale_target: bool = False, steps: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Return one forecast per country and a flag for forecasts that fell back to persistence.

    train_panel lets a test change the inputs at t without changing the training rows.
    scale_target and steps change how the graph models are trained; only robustness.py sets them.
    """
    group = GROUP[name]
    if name == "seasonal":
        return seasonal_forecast(panel.prices, horizon, t), np.zeros(len(panel.countries), dtype=bool)
    if group == "classical":
        history = panel.cpi[:t]
        return _classical(name, history[np.isfinite(history).all(axis=1)], horizon + 1)

    train_panel = train_panel or panel
    origins = training_origins(train_panel, horizon, t)
    y = train_panel.cpi[[s + horizon for s in origins]]
    no_fallback = np.zeros(len(panel.countries), dtype=bool)
    if seed is not None:
        seed_everything(seed)

    if name in ("ridge", "gradient_boosting", "mlp"):
        x = _tabular(train_panel, origins)
        x, x_new, target = x.reshape(-1, x.shape[-1]), _tabular(panel, [t])[0], y.ravel()
        if name == "ridge":
            return ridge_fit_predict(x, target, x_new, PARAMETERS["ridge"]["penalty"]), no_fallback
        if name == "gradient_boosting":
            return HistGradientBoostingRegressor(**PARAMETERS["gradient_boosting"]).fit(x, target).predict(x_new), no_fallback
        x, x_new = _standardise(x, x_new)
        network = MLP(x.shape[-1], PARAMETERS["network"]["hidden_dim"])
        fit_neural(network, x, target, PARAMETERS["network"]["epochs"], PARAMETERS["network"]["learning_rate"])
        return _predict(network, x_new), no_fallback

    x, x_new = _standardise(_sequences(train_panel, origins), _sequences(panel, [t]))
    hidden = PARAMETERS["network"]["hidden_dim"]
    if group == "neural":
        by_country = [np.swapaxes(item, 1, 2).reshape(-1, LOOKBACK, 2) for item in (x, x_new)]
        network = {"lstm": SequenceLSTM, "tcn": TemporalConvNet}[name](2, hidden)
        fit_neural(network, by_country[0], y.ravel(), PARAMETERS["network"]["epochs"], PARAMETERS["network"]["learning_rate"])
        return _predict(network, by_country[1]), no_fallback

    def graphs(source: Panel, origin: int) -> np.ndarray:
        # A quarter keeps its random graph. [seed, q], not seed + q: the sum gives one seed's graph to the next.
        return np.stack([build(source.trade[q], variant, np.random.default_rng([seed, q])) for q in range(origin - LOOKBACK, origin)])

    graph, graph_new = np.stack([graphs(train_panel, s) for s in origins]), graphs(panel, t)[None]
    centre, scale = (y.mean(), y.std()) if scale_target else (0.0, 1.0)
    network = {"gcn": GCN, "temporal_graph": TemporalGraph}[name](2, hidden)
    _fit_graph(network, x, graph, (y - centre) / scale, steps or PARAMETERS["network"]["epochs"])
    return centre + scale * _predict(network, x_new, graph_new)[0], no_fallback
