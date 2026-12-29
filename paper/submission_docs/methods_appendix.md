# Methods appendix

Sections 3 and 4 of the paper describe the method. This page adds the exact settings. They are stored in `src/models/v2_2/config.json`, and the protocol is `docs/research_protocol_v2_2.md`.

## Graph models

Both graph models use two inputs per country, inflation and energy inflation, and a hidden size of 16.

**GCN.** One graph convolution on the latest quarter, then a linear layer:

$$\hat{y} = \mathrm{ReLU}\left(X W_{own} + b + A X W_{others}\right)v + c$$

**Temporal Graph.** The same convolution in each of the last four quarters, then a one-layer LSTM and a linear layer on its last state.

$A$ is row-normalised with a zero diagonal. [docs/GRAPH_MODELS.md](../../docs/GRAPH_MODELS.md) describes the eight graphs.

## Other models

| Model | Settings |
|---|---|
| Constant 2% | 2% for every country and quarter |
| Persistence | Last observed inflation rate |
| ARIMA | AR(p) with a constant, p from 1 to 4 chosen by AIC, no differencing |
| ETS | Additive errors, no trend, no seasonality |
| VAR | One lag, with a constant |
| Shrinkage VAR | One lag, ridge penalty 1.0 on the slopes, unpenalised constant |
| Dynamic Factor | One factor with one lag, fitted to standardised series |
| Ridge | Penalty 1.0, standardised inputs, unpenalised constant |
| Gradient Boosting | 100 iterations, learning rate 0.05, L2 penalty 1.0 |
| MLP | One hidden layer |
| LSTM | One layer, four quarters of input |
| TCN | Two convolutions of width 2, four quarters of input |

## Training

The neural and graph models minimise mean squared error for 30 full-batch steps of Adam at a learning rate of 0.01. There is no weight decay, early stopping or tuning. Inputs are standardised with the training rows of each origin. Each model is trained with 20 seeds (42 to 61).

## Evaluation

- **Information:** at origin t, all inputs and training targets end at quarter t-1.
- **Test origins:** 2017Q1 to 2025Q3, which gives 35, 34 and 32 origins at horizons of 1, 2 and 4 quarters.
- **Calibration origins:** 2015Q1 to 2016Q4, only where the outcome falls before 2017Q1. They set the interval widths.
- **Tests:** Diebold-Mariano on absolute errors averaged over countries and seeds, with the Harvey-Leybourne-Newbold correction and Bartlett weights with h lags.
- **Confidence intervals:** 95%, from the standard error of the Diebold-Mariano test with a t distribution. The v2.2.0 file also has moving-block bootstrap intervals (`ci_low`, `ci_high`). They are too narrow for these skewed differences, so the paper does not report them and later runs leave them out.
- **Multiple testing:** Benjamini-Hochberg at 5%, separately for 78 primary and 384 secondary tests.
