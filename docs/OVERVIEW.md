# Project overview

This project tests whether bilateral trade networks help graph neural networks (GNNs) forecast quarterly inflation in 20 EU countries. Each GNN is compared with the same network run on an identity graph, which contains no trade links.

> **Status:** the saved v2.1 results contain a graph-construction error. In six of the seven trade graphs, a country's own inflation history has almost no weight. The code is fixed, but the benchmark has not been rerun. See Section 3.3 of the paper.

## Questions

1. Do GNNs forecast inflation more accurately than standard time-series and machine-learning models?
2. Does a trade graph lower the error of a GNN relative to the identity graph?
3. Do the differences hold across 20 random seeds?

## What the saved results show

- No GNN beats ARIMA significantly in any seed.
- The identity graph has the lowest error at every horizon, averaged over the two GNNs. Because of the error above, this does not show that trade links are uninformative.
- At four quarters, a constant 2% forecast has a lower error than every model.

The paper is in `paper/manuscript.md`. `ARCHITECTURE.md` describes the code and `REPRODUCIBILITY.md` lists the commands.
