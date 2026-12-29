# Project overview

This project tests whether bilateral trade networks help graph neural networks (GNNs) forecast quarterly inflation in the 27 EU countries. Each GNN is compared with the same network without links between countries.

## Questions

1. Do GNNs forecast inflation more accurately than standard time-series and machine-learning models?
2. Does a trade graph lower the error of a GNN relative to the same network without links?
3. Do trade weights do better than equal weights?

## What the results show

- No trade graph lowers the error of either GNN at any horizon, compared with the same network without links. The differences are 0.41 to 0.66 percentage points for the GCN and 0.02 to 0.14 for the Temporal Graph model, and none is statistically significant.
- Trade weights beat equal weights significantly in 3 of 30 comparisons, by about 1% of the error. The gain disappears when the network is trained with other settings.
- A seasonal mean has the lowest error at every horizon. Neither GNN differs significantly from ARIMA, a dynamic factor model or a constant 2% forecast.

The paper is in `paper/manuscript.md`. `ARCHITECTURE.md` describes the code and `REPRODUCIBILITY.md` lists the commands.
