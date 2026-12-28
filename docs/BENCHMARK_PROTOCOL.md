# Benchmark protocol

The locked protocol is `research_protocol_v2_1.md`, and the settings are in `experiments/results/v2_1/configs/benchmark_engine_v2_1.json`. This page is a summary.

## Periods

| Period | Forecast origins |
|---|---|
| Training | 2011Q2 to 2014Q4 |
| Validation | 2015Q1 to 2016Q4 |
| Test | 2017Q1 to 2025Q3 |

The test period has 35 origins at h = 1, 34 at h = 2 and 32 at h = 4.

## At each origin t

1. Model inputs stop at quarter t-1.
2. Each model is refitted and forecasts inflation in quarter t+h, for h = 1, 2 and 4.
3. The learned models train on targets up to quarter t. The classical models see inflation only up to t-1, so the learned models have one more quarter of information. This is a known flaw.

## Models

- **Classical:** persistence, ARIMA, VAR, BVAR (a ridge-shrinkage VAR), ETS and a dynamic factor model.
- **Regression:** ridge and gradient boosting.
- **Neural, no graph:** MLP, LSTM and TCN.
- **Graph:** GCN and Temporal Graph, each on eight graphs.

The five neural models run with 20 seeds (42 to 61). The other eight run once. The total is 39,188 combinations of model, graph, seed, horizon and origin.
