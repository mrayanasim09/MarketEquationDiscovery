# Benchmark protocol

The protocol is `research_protocol_v2_3.md`, which builds on `research_protocol_v2_2.md`, and the settings are in `src/models/v2_2/config.json`. This page is a summary. `research_protocol_v2_3_extensions.md` adds a Minnesota BVAR, a global VAR and tuned networks, and `research_protocol_v2_3_followup.md` the checks made after a critical review. `research_protocol_v2_1.md` describes the earlier run, whose results the paper no longer uses.

## At each origin t

1. Inputs and training targets stop at quarter t-1, for every model.
2. Each model is refitted and forecasts inflation in quarter t+h, for h = 1, 2 and 4.

The test origins run from 2017Q1 to 2025Q3: 35 at h = 1, 34 at h = 2 and 32 at h = 4. Origins from 2015Q1 to 2016Q4 set the interval widths, if the outcome falls before 2017Q1.

## Models

- **Classical:** constant 2%, seasonal mean, persistence, ARIMA, VAR, a ridge-shrinkage VAR, ETS and a dynamic factor model.
- **Regression:** ridge and gradient boosting.
- **Neural, no graph:** MLP, LSTM and TCN.
- **Graph:** GCN and Temporal Graph, each on eight graphs.

The five neural and graph models run with 20 seeds (42 to 61). The other ten run once. The total is 39,390 combinations of model, graph, seed, horizon and origin.
