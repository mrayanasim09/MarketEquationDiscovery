# Project overview

This project tests whether bilateral trade networks help graph neural networks (GNNs) forecast quarterly inflation in 20 EU countries. Each GNN is compared with the same network without links between countries.

## Questions

1. Do GNNs forecast inflation more accurately than standard time-series and machine-learning models?
2. Does a trade graph lower the error of a GNN relative to the same network without links?
3. Do trade weights do better than equal weights?

## What the results show

- No trade graph lowers the error of either GNN at any horizon, compared with the same network without links. The differences are 0.45 to 0.66 percentage points for the GCN and 0.02 to 0.10 for the Temporal Graph model, and none is statistically significant.
- Trade weights beat equal weights significantly in 4 of 30 comparisons, by at most 0.023 points.
- Neither GNN differs significantly from any of eight other models, including ARIMA and a constant 2% forecast.

The paper is in `paper/manuscript.md`. `ARCHITECTURE.md` describes the code and `REPRODUCIBILITY.md` lists the commands.
