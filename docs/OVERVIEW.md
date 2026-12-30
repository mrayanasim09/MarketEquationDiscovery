# Project overview

This project tests whether bilateral trade networks help graph neural networks (GNNs) forecast quarterly inflation in the 27 EU countries. Each model that can use links is compared with itself without links and with equal weights.

## Questions

1. Do links between countries lower the error of a forecast?
2. Does foreign inflation carry information, even if the error does not fall?
3. Do trade weights do better than equal weights?

## What the results show

- Import shares never lower the error significantly. In 41 of 45 comparisons of model version and horizon, the error is higher than without links.
- The error common to all countries is higher with links in all 45 comparisons. The country-specific part is lower in 35, but equal weights do at least as well in 41 of 45, so this gain does not depend on who trades with whom. None of these differences is significant.
- A seasonal autoregression for each country, without links, has a lower error than every network at every horizon, though not significantly.
- These results do not rule out that inflation spreads along trade links. In simulated panels that follow the actual path of common inflation, a comparison with no links never finds a spillover, even a strong one. In-sample regressions have more power. Their estimates of the spillover are positive but imprecise, and the regressions were chosen or added after seeing these data.

The paper is in `paper/manuscript.md`. `ARCHITECTURE.md` describes the code and `REPRODUCIBILITY.md` lists the commands.
