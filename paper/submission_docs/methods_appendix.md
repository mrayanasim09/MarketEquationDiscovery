# Methods appendix for the saved v2.1 results

Sections 3 and 4 of the paper describe the method. This page adds the equations and exact settings.

## Graph models

Both graph models use two inputs per country, inflation and energy inflation, and a hidden size of 16.

**GCN.** One graph convolution on the latest quarter, then a linear layer:

$$\hat{y} = \mathrm{ReLU}\left(A(XW + b)\right)w + c$$

**Temporal Graph.** The same convolution in each of the last four quarters, then a one-layer LSTM and a linear layer on its last state.

$A$ is row-normalised. In the saved results, the own-country weight in $A$ is close to zero for every graph except `import_dependence` and `identity_no_trade`. [docs/GRAPH_MODELS.md](../../docs/GRAPH_MODELS.md) describes the eight graphs.

## Other models

| Model | Settings |
|---|---|
| ARIMA | AR(p) with a constant, p from 1 to 4 chosen by AIC, no differencing |
| VAR | One lag. The code tries to choose up to two lags by AIC, but that step fails and it uses one |
| BVAR | One lag, ridge penalty 1.0, no intercept, no Minnesota prior |
| ETS | Additive errors, no trend, no seasonality |
| Dynamic Factor | One factor with one lag, no constant |
| Ridge | Penalty 1.0, no intercept |
| Gradient Boosting | 100 iterations, learning rate 0.05, L2 penalty 1.0 |
| MLP | One hidden layer |
| LSTM | One layer, four quarters of input |
| TCN | Two convolutions of width 2, four quarters of input |

## Training

The neural and graph models minimise mean squared error for 30 epochs with Adam at a learning rate of 0.01. There is no weight decay, early stopping or tuning. Each model is trained with 20 seeds (42 to 61).

## Evaluation

- **Training origins:** 2011Q2 to 2014Q4 at first, then expanding.
- **Validation origins:** 2015Q1 to 2016Q4. They set the interval widths and choose no parameters. Their outcomes run to 2017Q4, so they overlap the test period.
- **Test origins:** 2017Q1 to 2025Q3, which gives 35, 34 and 32 origins at horizons of 1, 2 and 4 quarters.
- **Tests:** Diebold-Mariano with the Harvey-Leybourne-Newbold correction and Bartlett weights with h-1 lags, against ARIMA, ETS, Dynamic Factor, Ridge, Gradient Boosting, LSTM and TCN.
- **Confidence intervals:** moving-block bootstrap, 2,000 draws, blocks of four quarters.
- **Multiple testing:** Benjamini-Hochberg at 5% within each GNN, graph and horizon (140 tests).

The settings are stored in `experiments/results/v2_1/configs/benchmark_engine_v2_1.json`, and the input data hashes in `data/processed/v2/transformation_validation.json`.
