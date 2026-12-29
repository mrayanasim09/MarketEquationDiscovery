---
title: "Temporal Architecture or Trade Topology? A Pseudo-Out-of-Sample Ablation of Spatio-Temporal Graph Neural Networks for EU Inflation Forecasting"
author:
  - name: Rayyan Asim
    affiliation: Independent Researcher
    email: mrayanasim09@gmail.com
    orcid: 0009-0005-7280-730X
date: "2026-12-29"
abstract: |
  We test whether bilateral trade networks help graph neural networks (GNNs) forecast quarterly consumer price inflation in 20 European Union countries. Thirteen model families forecast one, two and four quarters ahead from origins between 2017Q1 and 2025Q3. Two of them, a graph convolutional network and a graph network with an LSTM, are each run on seven trade-based graphs and on an identity graph that contains no trade information. Averaged over the two GNNs, the identity graph has the lowest mean absolute error at every horizon. The margin over the closest trade graph is 0.01 to 0.04 percentage points. The other six trade graphs do worse by more, but a coding error removed almost all of each country's own inflation history from them, so their results do not measure the value of trade links. No GNN beats ARIMA significantly in any of 20 random seeds. At four quarters, a constant forecast of 2% has a lower error than every model we estimate. The benchmark therefore gives no evidence that trade links improve these forecasts, and it does not show that they are uninformative. A corrected rerun is needed to settle that question.
keywords:
  - inflation forecasting
  - graph neural networks
  - trade networks
  - ablation study
  - Diebold-Mariano test
  - expanding window evaluation
  - macroeconomic panel forecasting
jel: "C32, C33, C53, E31, E37, F14"
journal: "International Journal of Forecasting"
---

**JEL Codes:** C32, C33, C53, E31, E37, F14

**Keywords:** inflation forecasting; graph neural networks; trade networks; ablation study; Diebold--Mariano test; expanding window evaluation; macroeconomic panel forecasting

# 1. Introduction

Most inflation forecasts treat each economy separately. Supply shocks do not: a price increase in one country raises import costs in the countries that buy from it. Graph neural networks (GNNs) can represent this directly. Countries are nodes, trade flows are weighted edges, and each country's forecast can use the recent inflation of its trading partners.

A GNN that forecasts well is not evidence that the trade network matters. The same network also contains a nonlinear layer, a set of input features and, in some designs, a recurrent model of time. To separate these, a GNN must be compared with itself after the trade links are removed. We make that comparison by replacing the trade graph with an identity matrix, which leaves the architecture unchanged and removes all cross-country information.

We ask three questions:

1.  Do GNNs forecast quarterly inflation in EU countries more accurately than ARIMA, exponential smoothing, vector autoregressions, a factor model, ridge regression and gradient boosting?
2.  Does a trade graph lower the error of a GNN relative to an identity graph?
3.  Do the differences hold across 20 random seeds after correcting for multiple tests?

The study covers 20 EU member states, quarterly data and forecast targets from 2011Q3 to 2025Q4. The models use only past inflation, energy prices and simple functions of inflation and trade. The results may not carry over to monthly data, other countries or richer predictors.

The benchmark contains 13 model families, eight graphs, three horizons and 20 seeds, which gives 39,188 combinations of model, graph, seed, horizon and forecast origin, and 783,760 country forecasts.

While revising the paper we found an error in how most of the trade graphs were built (Section 3.3). It affects the comparison in question 2, and the benchmark has not yet been rerun. We report the saved results, state which comparisons the error affects, and list the corrections to earlier drafts in the Appendix.

# 2. Related literature

## 2.1 Inflation forecasting

Simple forecasts of inflation are hard to beat. Atkeson and Ohanian (2001) find that Phillips-curve forecasts of US inflation do no better than a naive one, and Stock and Watson (2007) show that US inflation became harder to forecast relative to simple univariate models. Faust and Wright (2013) review the wider evidence.

Vector autoregressions use several series at once but have many parameters in large panels. Bayesian shrinkage reduces that problem (Bańbura et al., 2010; Giannone et al., 2015). Medeiros et al. (2021) find that machine learning methods, random forests in particular, improve US inflation forecasts when many predictors are available. Goulet Coulombe et al. (2022) attribute much of the gain from machine learning in macroeconomic forecasting to nonlinearity.

Evidence on neural networks is mixed. Makridakis et al. (2018) find that statistical methods outperform machine learning methods on a large set of monthly series. Hewamalage et al. (2021) conclude that recurrent networks are competitive in many situations but do not win everywhere.

## 2.2 Cross-country inflation and trade

Ciccarelli and Mojon (2010) find that a common factor accounts for nearly 70% of the variance of inflation in 22 OECD countries. Auer et al. (2019) study producer prices and attribute half of their global component to international input linkages. Dewachter et al. (2012) estimate a spatial VAR for 11 European countries and find spillovers in inflation, output and interest rates. Their results are similar for weights based on borders, distance and trade.

The global VAR of Pesaran et al. (2004) links each country to a weighted average of foreign variables, usually with trade weights. It is the closest linear counterpart to a GNN on a trade graph. We do not estimate one. Our cross-country linear comparators are a VAR, a ridge-shrinkage VAR and a dynamic factor model, and none of them uses trade weights. Panel VARs are a further alternative (Canova and Ciccarelli, 2013).

Two forecasting studies compare trade weights with other weights. Martin and Crespo Cuaresma (2017) find that global VARs with trade weights forecast worse than versions with financial or distance weights. Kabukçuoğlu and Martínez-García (2018) find that foreign inflation improves inflation forecasts for 14 advanced economies, and that no weighting scheme does consistently better than equal weights. Nason and Palasciano (2025) forecast UK consumer prices with network autoregressions built on randomly generated networks and report gains over standard benchmarks. A useful forecast from a network model is therefore not evidence for the particular network used.

## 2.3 Graph neural networks

A graph convolutional network averages the features of a node's neighbours, with weights from an adjacency matrix, and passes the result through a learned layer (Kipf and Welling, 2017). Spatio-temporal versions add a recurrent or convolutional model of time (Li et al., 2018; Wu et al., 2021). Kawamoto et al. (2018) analyse an untrained GNN and ask how much of its performance on graph partitioning comes from the architecture and how much from training. We ask a related question about forecasting: how much comes from the architecture and how much from the edges.

## 2.4 Why trade links might help

If country $i$ imports from country $j$, higher prices in $j$ raise costs in $i$, and the effect should grow with $j$'s share of $i$'s imports. Input-output linkages can pass the same shock on to further countries with a delay. A factor model captures shocks that are common to all countries but gives them no bilateral structure. A GNN with import-share weights lets each country respond to its own suppliers. That is the channel this paper sets out to test.

# 3. Data

## 3.1 Countries and variables

The panel covers Austria (AUT), Belgium (BEL), Bulgaria (BGR), Croatia (HRV), Cyprus (CYP), Czechia (CZE), Denmark (DNK), Estonia (EST), Finland (FIN), France (FRA), Germany (DEU), Greece (GRC), Hungary (HUN), Ireland (IRL), Italy (ITA), Latvia (LVA), Lithuania (LTU), Luxembourg (LUX), Malta (MLT) and the Netherlands (NLD).

The target is the year-over-year percentage change in the quarterly average of the harmonised index of consumer prices (HICP), from Eurostat. The models use the following inputs:

- **Inflation:** the country's own year-over-year HICP inflation.
- **Energy inflation:** the year-over-year change in the HICP for electricity, gas and other fuels (COICOP 04.5).
- **Inflation volatility:** the standard deviation of the country's inflation over the last four quarters.
- **Trade exposure:** total exports to, and total imports from, the other 19 countries, in euros.

Ridge regression, gradient boosting and the MLP use all five values. The LSTM, the TCN and both GNNs use inflation and energy inflation only. The remaining models use inflation only.

**Table 1: Year-over-year HICP inflation, 2011Q3--2025Q4 (percent)**

<!-- table 1 -->

| Country | Quarters | Mean | Std. dev. | Min | Max |
| :--- | ---: | ---: | ---: | ---: | ---: |
| AUT | 58 | 2.94 | 2.43 | 0.62 | 11.09 |
| DEU | 58 | 2.41 | 2.38 | -0.60 | 10.81 |
| EST | 58 | 4.26 | 5.23 | -1.44 | 24.14 |
| FRA | 58 | 1.89 | 1.81 | -0.24 | 7.00 |
| GRC | 58 | 1.38 | 2.89 | -2.22 | 11.54 |
| HUN | 58 | 4.68 | 5.60 | -0.95 | 25.88 |
| ITA | 58 | 2.00 | 2.67 | -0.39 | 12.50 |
| NLD | 58 | 2.69 | 2.92 | -0.47 | 14.11 |
| All 20 countries, pooled | 1160 | 2.60 | 3.49 | -2.32 | 25.88 |

<!-- end table 1 -->

*Notes: Each quarter is counted once per country. Eight of the 20 countries are shown. Source: Eurostat.*

All data are final revised releases. HICP is seldom revised by much, but trade data are, so the exercise is not a real-time evaluation (Stark and Croushore, 2002).

## 3.2 Sample

Quarterly inflation is available from 2011Q1 because the source files start in 2010 and a year-over-year change needs four earlier quarters. The first forecast origin is 2011Q2. Origins are divided into training (2011Q2--2014Q4), validation (2015Q1--2016Q4) and test (2017Q1--2025Q3) periods. The test period has 35 origins at $h = 1$, 34 at $h = 2$ and 32 at $h = 4$.

## 3.3 Trade graphs

Monthly bilateral exports from Eurostat Comext are summed to quarters. For each quarter, entry $A_{ij}$ is the value of exports from country $i$ to country $j$ in euros. Table 2 lists the eight graphs built from these matrices. Each is row-normalised, so row $i$ holds the weights that country $i$ places on the inputs of other countries.

**Table 2: Graph construction**

| Graph | Weight that country $i$ places on country $j$ |
|:---|:----------------------------------------------------|
| `directed_trade` | Exports from $i$ to $j$ |
| `log_trade` | $\log(1 + \text{exports from } i \text{ to } j)$ |
| `import_dependence` | Exports from $i$ to $j$, divided by total imports of $j$ |
| `top_k_incoming` | Exports from $i$ to $j$, kept only if $i$ is among the five largest suppliers of $j$ |
| `reversed` | Imports of $i$ from $j$ |
| `undirected` | Exports plus imports between $i$ and $j$ |
| `degree_preserving_random` | Export values shuffled at random among existing links |
| `identity_no_trade` | None; each country uses only its own inputs |

Only `reversed` gives the import shares described in Section 2.4. The names `import_dependence` and `top_k_incoming` suggest an importer's view, but in both cases each row describes a country's export destinations.

**An error in the saved results.** Each graph should also keep a country's own inputs through a self-loop. The code added a self-loop of 1 to the unnormalised weights. In five trade graphs those weights are in euros, so after normalisation the median own-country weight was about $10^{-10}$. In `log_trade` it was 0.003. These six graphs therefore forecast a country's inflation almost entirely from other countries' data. The exceptions are `import_dependence`, whose weights are shares and whose median own-country weight was 0.67, and the identity graph, where it is 1. The code has been corrected. All results below predate the correction.

## 3.4 Files

| File | Rows | SHA-256 (first 16 characters) |
|:---|---:|:---|
| `forecast_samples.csv` | 3,400 | `40af80c02a3338ef` |
| `forecasts.parquet` | 783,760 | `363e6994d44b575a` |
| `metrics.parquet` | 9,312 | `22bd6677c9a89d5d` |
| `dm_tests.parquet` | 6,720 | `d2d383a021dcb877` |

# 4. Methods

## 4.1 Evaluation design

The evaluation is pseudo-out-of-sample with an expanding window. At origin $t$, model inputs end at $t-1$, and each model forecasts inflation in quarter $t+h$ for $h = 1, 2, 4$. The label $h = 1$ therefore refers to a target two quarters after the last observed inflation rate.

Every model is re-estimated at every test origin. At the first one, the GCN has 23 training quarters at $h = 1$, 22 at $h = 2$ and 20 at $h = 4$. By the last origin these grow to 57, 55 and 51. The other learned models have three fewer because they need four quarters of input history.

The learned models have a small advantage in information. Their training targets run up to quarter $t$, while the classical models see inflation only up to $t-1$. This favours ridge regression, gradient boosting and all neural and graph models.

No model was tuned. Each has a single configuration, fixed in advance (Table 3). The validation period was used only to set the width of the prediction intervals.

## 4.2 Models

**Table 3: Model configurations**

| Group | Model | Configuration |
|:---|:---|:---------------------------------------|
| Time series | Persistence | Last observed inflation rate |
| | ARIMA | AR($p$), with $p \le 4$ chosen by AIC |
| | ETS | Additive errors, no trend, no seasonality |
| | VAR | Lag 1, 20 countries |
| | BVAR | Lag 1, 20 countries, ridge penalty 1.0, no intercept |
| | Dynamic Factor | One factor with one lag |
| Regression | Ridge | Penalty 1.0, no intercept |
| | Gradient Boosting | 100 iterations, learning rate 0.05, L2 penalty 1.0 |
| Neural, no graph | MLP | 1 hidden layer |
| | LSTM | 1 layer, four quarters of input |
| | TCN | 2 convolutions, four quarters of input |
| Graph | GCN | 1 graph convolution, one quarter of input |
| | Temporal Graph | 1 graph convolution and an LSTM, four quarters of input |

The five neural and graph models have hidden size 16 and are trained for 30 epochs with the Adam optimiser at a learning rate of 0.01. They range from 65 parameters (GCN) to 2,241 (Temporal Graph). Each is trained with 20 random seeds (42 to 61). Using the same settings for all of them keeps the comparison simple, but none of them is shown at its best.

The model labelled BVAR is a first-order VAR estimated with a ridge penalty. All coefficients shrink towards zero, not towards a random walk, so it is not a VAR with a Minnesota prior (Litterman, 1986). Neither it nor the ridge regression has an intercept, which pulls their forecasts towards zero. Both should be read as weak comparators.

The dynamic factor model returned the persistence forecast at five origins (2022Q2 to 2023Q2) at every horizon. The code falls back to persistence when estimation fails, which is the likely cause.

## 4.3 Graph models

The GCN applies one graph convolution to the latest available inputs:

$$\mathbf{H} = \mathrm{ReLU}\!\left(\tilde{\mathbf{A}}\mathbf{X}\mathbf{W}\right), \qquad \hat{\mathbf{y}} = \mathbf{H}\mathbf{v},$$

where $\tilde{\mathbf{A}}$ is the row-normalised graph, $\mathbf{X}$ holds the two inputs for the 20 countries, and $\mathbf{W}$ and $\mathbf{v}$ are learned. Intercepts are omitted from the notation.

The Temporal Graph model applies the same convolution to each of the last four quarters, using the trade graph of that quarter, and passes the sequence for each country to an LSTM. A linear layer turns the final LSTM state into the forecast. The model has no attention mechanism.

With the identity graph, $\tilde{\mathbf{A}} = \mathbf{I}$. The GCN then becomes a pooled neural network on each country's own inputs, and the Temporal Graph model becomes a pooled LSTM with an extra input layer.

## 4.4 Prediction intervals

Intervals are normal and centred on the point forecast. Each model has one standard deviation, estimated from its validation errors and used at every horizon. The BVAR intervals are an exception: they use a value of 1.05 that no validation run produced. The validation estimate is 1.086, which would change the BVAR's CRPS to 1.951, 3.408 and 5.862.

## 4.5 Statistical tests

We compare each GNN with seven models: ARIMA, ETS, Dynamic Factor, Ridge, Gradient Boosting, LSTM and TCN. Persistence, the MLP, the VAR and the BVAR are not included. For each graph, seed and horizon, we average absolute errors over countries at each origin and apply the test of Diebold and Mariano (1995) with the small-sample correction of Harvey et al. (1997). The variance uses Bartlett weights with $h-1$ lags. Confidence intervals come from a moving-block bootstrap with 2,000 draws and blocks of four quarters.

P-values are adjusted with the method of Benjamini and Hochberg (1995) at a 5% rate. The adjustment is made within each combination of GNN, graph and horizon, which contains 140 tests (20 seeds and seven comparators). We report the number of seeds in which the GNN has a significantly lower error, and call a result consistent if that number exceeds 10.

Seeds share the same data, so agreement across seeds measures sensitivity to initialisation. It does not add evidence about new data. We also did not test the trade graphs against the identity graph directly.

# 5. Results

## 5.1 Point forecasts

**Table 4: MAE and RMSE by model (percentage points)**

<!-- table 4 -->

| Model | MAE h=1 | MAE h=2 | MAE h=4 | RMSE h=1 | RMSE h=2 | RMSE h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARIMA | **1.699** | 2.494 | 3.716 | **2.736** | 4.156 | 6.377 |
| GCN (no-trade) | 1.707 | 2.499 | 3.668 | 2.750 | 4.248 | 6.164 |
| TCN | 1.770 | 2.813 | 3.610 | 2.953 | 4.856 | 5.833 |
| MLP | 1.774 | 2.673 | 3.970 | 2.813 | 4.471 | 6.564 |
| Persistence | 1.783 | 2.507 | 3.566 | 2.901 | **4.034** | 5.663 |
| ETS | 1.783 | 2.508 | 3.566 | 2.901 | 4.035 | 5.664 |
| Gradient Boosting | 1.892 | 2.940 | 3.983 | 3.116 | 4.556 | 5.769 |
| Dynamic Factor | 1.920 | 2.618 | 3.758 | 2.983 | 4.140 | 5.871 |
| Temporal Graph (no-trade) | 1.999 | **2.358** | **2.840** | 3.604 | 4.140 | **4.831** |
| LSTM | 2.183 | 2.485 | 2.967 | 3.768 | 4.284 | 4.952 |
| BVAR | 2.341 | 3.857 | 6.312 | 3.534 | 5.947 | 10.213 |
| Ridge | 2.420 | 3.381 | 4.502 | 3.152 | 4.982 | 6.780 |
| VAR | 3.046 | 5.174 | 8.973 | 4.524 | 7.923 | 14.088 |

<!-- end table 4 -->

*Notes: Neural and graph models are averaged over 20 seeds. GNNs use the identity graph. Lowest value in each column in bold.*

At $h = 1$, ARIMA (1.699) and the GCN (1.707) have nearly the same MAE. At $h = 2$, the Temporal Graph model has the lowest MAE (2.358), 5% below ARIMA (2.494). At $h = 4$ it is 24% below ARIMA (2.840 against 3.716). No GNN is significantly better than ARIMA in any seed, and the GCN is significantly worse in one seed at $h = 1$.

The low error at $h = 4$ is not specific to the graph model. The LSTM, which has no graph, is second at 2.967, and the remaining models are at 3.566 or higher.

A constant forecast of 2% puts these numbers in context. It has an MAE of 2.478, 2.528 and 2.631 at $h = 1, 2, 4$. It does worse than 12 of the 13 models at $h = 1$ and better than all 13 at $h = 4$. We added this benchmark after seeing the results, and it is not part of the tests.

## 5.2 Trade graphs against the identity graph

**Table 5: Results by graph, averaged over the two GNNs**

<!-- table 5 -->

| Graph | MAE h=1 | MAE h=2 | MAE h=4 | CRPS h=1 | CRPS h=2 | CRPS h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `identity_no_trade` | **1.853** | **2.428** | **3.254** | **1.530** | **2.071** | **2.854** |
| `import_dependence` | 1.872 | 2.438 | 3.298 | 1.540 | 2.074 | 2.895 |
| `directed_trade` | 2.027 | 2.498 | 3.369 | 1.660 | 2.112 | 2.951 |
| `undirected` | 2.039 | 2.512 | 3.388 | 1.670 | 2.125 | 2.968 |
| `reversed` | 2.043 | 2.517 | 3.399 | 1.674 | 2.130 | 2.980 |
| `log_trade` | 2.062 | 2.509 | 3.369 | 1.690 | 2.118 | 2.945 |
| `top_k_incoming` | 2.079 | 2.551 | 3.306 | 1.710 | 2.168 | 2.898 |
| `degree_preserving_random` | 2.123 | 2.564 | 3.382 | 1.749 | 2.172 | 2.961 |

<!-- end table 5 -->

*Notes: Averages over the GCN and the Temporal Graph model and over 20 seeds. Six trade graphs are affected by the error in Section 3.3; `import_dependence` and the identity graph kept each country's own inputs.*

The identity graph has the lowest average MAE and CRPS at every horizon. The closest trade graph is `import_dependence`, whose MAE is higher by 0.020, 0.010 and 0.045. For the GCN alone, `import_dependence` has a slightly lower MAE than the identity graph at $h = 2$ (2.497 against 2.499) and a slightly lower CRPS at $h = 1$ and $h = 2$.

At $h = 1$ and $h = 2$ the other six graphs are clearly worse: their MAE exceeds that of the identity graph by 0.17 to 0.27 and by 0.07 to 0.14. These are the six graphs that lost almost all of each country's own inputs. The pattern is what one would expect if own history matters and was removed. It says little about whether trade weights help once own history is kept.

![Mean absolute error by graph and horizon, averaged over the two GNNs and 20 seeds. Lighter cells are more accurate.](experiments/results/v2_1/manuscript/graph_variant_heatmap.png){#fig:heatmap width=85%}

## 5.3 Probabilistic forecasts

**Table 6: CRPS and coverage of 80% intervals**

<!-- table 6 -->

| Model | CRPS h=1 | CRPS h=2 | CRPS h=4 | Cov-80 h=1 | Cov-80 h=2 | Cov-80 h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARIMA | 1.397 | 2.145 | 3.328 | 0.634 | 0.532 | 0.442 |
| GCN (no-trade) | **1.378** | 2.131 | 3.257 | 0.618 | 0.552 | 0.481 |
| TCN | 1.477 | 2.466 | 3.210 | 0.616 | 0.512 | 0.421 |
| MLP | 1.444 | 2.300 | 3.553 | 0.587 | 0.497 | 0.399 |
| Persistence | 1.480 | 2.153 | 3.179 | 0.616 | 0.531 | 0.458 |
| ETS | 1.481 | 2.153 | 3.179 | 0.616 | 0.529 | 0.463 |
| Gradient Boosting | 1.579 | 2.560 | 3.542 | 0.613 | 0.485 | 0.348 |
| Dynamic Factor | 1.574 | 2.230 | 3.317 | 0.573 | 0.496 | 0.387 |
| Temporal Graph (no-trade) | 1.682 | **2.010** | **2.451** | 0.624 | 0.576 | 0.522 |
| LSTM | 1.842 | 2.129 | 2.581 | 0.551 | 0.517 | 0.485 |
| BVAR | 1.959 | 3.419 | 5.873 | 0.487 | 0.371 | 0.347 |
| Ridge | 1.993 | 2.950 | 4.073 | 0.283 | 0.263 | 0.255 |
| VAR | 3.139 | 4.337 | 7.128 | 0.980 | 0.906 | 0.792 |

<!-- end table 6 -->

*Notes: CRPS is the continuous ranked probability score; lower is better. Cov-80 is the share of outcomes inside the 80% interval. Neural and graph models are averaged over 20 seeds, and GNNs use the identity graph.*

The CRPS ranking is close to the MAE ranking. Coverage is poor. For every model except the VAR, the 80% intervals contain between 26% and 63% of outcomes, and coverage falls as the horizon grows. The interval widths were set on 2015--2016 origins, when inflation was low and stable, and were not widened for longer horizons. The VAR has much wider intervals because its validation errors were large, so its coverage is higher.

![Coverage of the 80% and 95% prediction intervals by model, averaged over horizons. Dashed lines mark the nominal rates.](experiments/results/v2_1/manuscript/prediction_interval_coverage.png){#fig:coverage_bar width=85%}

## 5.4 Significance tests

**Table 7: Seeds in which the GNN has a significantly lower error**

<!-- table 7 -->

| Graph model | Graph | h | Comparator | Significant seeds |
| :--- | :--- | :--- | :--- | ---: |
| GCN | `identity_no_trade` | 1 | Ridge | 18/20 |
| GCN | `import_dependence` | 1 | Ridge | 18/20 |
| GCN | `directed_trade` | 1 | Ridge | 14/20 |
| GCN | `identity_no_trade` | 2 | Ridge | 13/20 |
| GCN | `identity_no_trade` | 4 | Ridge | 0/20 |
| Temporal Graph | `identity_no_trade` | 1 | LSTM | 18/20 |
| Temporal Graph | `identity_no_trade` | 2 | LSTM | 1/20 |
| GCN | `identity_no_trade` | 1 | ARIMA | 0/20 |
| GCN | `identity_no_trade` | 2 | ARIMA | 0/20 |
| Temporal Graph | `identity_no_trade` | 4 | ARIMA | 0/20 |

<!-- end table 7 -->

*Notes: Number of seeds, out of 20, with a lower average loss and an adjusted p-value below 0.05.*

GNNs win consistently in two cases. The GCN beats Ridge at $h = 1$ and $h = 2$ on all eight graphs. The Temporal Graph model beats the LSTM at $h = 1$, but only with the identity graph. Against ARIMA, ETS, Dynamic Factor, Gradient Boosting and TCN, no GNN wins in more than half of the seeds at any horizon, and against ARIMA none wins in a single seed. No result at $h = 4$ is consistent. In no case does a comparator beat a GNN in more than half of the seeds.

The wins over Ridge carry little weight, because the ridge model has no intercept.

Figure 3 shows the forecasts for one country, Figure 4 the errors of all models with their range over seeds, and Figure 5 the distribution of errors at $h = 1$.

![Forecasts for France at $h = 1$: actual inflation, ARIMA and the Temporal Graph model with the `directed_trade` graph, seed 42.](experiments/results/v2_1/manuscript/forecast_comparison.png){#fig:forecast_comp width=90%}

![Mean absolute error by model and horizon. GNNs use the identity graph. Lines show the range over 20 seeds.](experiments/results/v2_1/manuscript/performance_by_horizon.png){#fig:perf_horizon width=95%}

![Forecast errors at $h = 1$ (actual minus forecast), pooled over countries, origins and seeds. GNNs use the identity graph.](experiments/results/v2_1/manuscript/error_distribution.png){#fig:error_dist width=90%}

# 6. Discussion

## 6.1 What the comparison shows

The benchmark gives no support for the claim that trade links improve these forecasts. The one trade graph that kept each country's own history performs almost the same as the graph with no trade links. That graph weights export destinations, so the import-share channel in Section 2.4 has not been tested in working form.

An exploratory rerun of the GCN with the corrected self-loop, on 5 to 10 seeds, reduced the gap between trade graphs and the identity graph at $h = 1$ from about 0.16 to below 0.01. It used the same training targets as the original run, including the extra quarter described in Section 4.1. We treat it as a sign of what the corrected benchmark may show and do not base conclusions on it.

If the corrected results also show no gain, there are at least three possible explanations, and this design cannot separate them. Own inflation and energy prices may already contain the information in partners' inflation. Quarterly averages may hide spillovers that take place within a few months. Trade values may be poor measures of price pass-through, which also depends on invoicing currency, market structure and the scope for substitution.

## 6.2 Horizon

The two models with an LSTM have the lowest errors at $h = 4$ and rank ninth and tenth at $h = 1$. The constant 2% forecast shows the same pattern in a stronger form. One reading is that the LSTM models return more quickly to average inflation, which paid off when inflation fell back after 2022. We have not tested this.

## 6.3 Limitations

1.  **Self-loop error.** Six of the seven trade graphs lost almost all own-country information (Section 3.3). Question 2 needs a rerun.
2.  **Unequal information.** The learned models train on one more quarter of inflation than the classical models (Section 4.1). A fair cutoff would probably raise their errors.
3.  **Weak comparators.** The ridge model, the BVAR and the dynamic factor model have no constant, which pulls their forecasts towards zero. The dynamic factor model also fell back to persistence at five origins. No global VAR is included.
4.  **No tuning.** All neural and graph models share one configuration. Tuning each of them could change the ranking.
5.  **Little training data.** The first forecasts rest on 17 to 23 quarters of data, few for a model with up to 2,241 parameters.
6.  **One inflation surge.** The test period contains a single episode of high inflation, which has a large effect on average errors. With 32 to 35 origins, the tests can detect only large differences.
7.  **Prediction intervals.** Coverage is far below the nominal rate, so the CRPS results are secondary. The interval widths also use outcomes up to 2017Q4, which overlap the start of the test period. Point forecasts are not affected.
8.  **Revised data.** The study does not reproduce what a forecaster would have known at the time.
9.  **Scope.** The results apply to 20 EU countries, quarterly data and a small set of inputs. They are about forecast accuracy and do not identify causes of inflation.

## 6.4 Next steps

The corrected benchmark will keep own-country and partner information in separate terms, so that no graph can remove a country's own history. It will use the same information cutoff for every model, add constants to the linear and factor models, set interval widths before the test period, include the constant 2% forecast, and compare trade graphs directly with the identity graph and with equal weights. Equal weights matter because Kabukçuoğlu and Martínez-García (2018) find them hard to beat.

Monthly data are the natural extension. Eurostat publishes both HICP and bilateral trade monthly, and spillovers that last a few months are easier to see at that frequency.

# 7. Conclusion

In this benchmark, GNNs do not forecast EU inflation reliably better than an autoregression. Graph and non-graph models with an LSTM have the lowest errors four quarters ahead, yet a constant 2% forecast does better still. Replacing the trade graph with an identity graph does not raise the average error at any horizon.

The last result cannot be read as evidence that trade links are uninformative, because most of the trade graphs were built with an error that removed each country's own history. The identity-graph control helped us find it. A trade graph that performs much worse than no graph can point to a fault in how the graph is built, and studies that use GNNs on economic networks should report both this control and the weight each node places on itself.

# Data and code availability

HICP and energy prices come from the Eurostat HICP database, and bilateral trade from Eurostat Comext. The code, configuration, raw and processed data are at <https://github.com/mrayanasim09/MarketEquationDiscovery>. The forecast, metric and test files are not in the repository; Section 3.4 lists their hashes. An earlier and different version of this project is on SSRN: <https://doi.org/10.2139/ssrn.7009041>.

The script `reproduce.sh` runs a corrected version of the benchmark (v2.2), not the run reported here. The code that produced the reported results was removed from the current version and remains in the repository history. Because the self-loop had already been corrected in it, it will not reproduce the GNN results reported here.

# Declarations

**Conflict of interest:** none. **Funding:** none.

# Appendix: Corrections to earlier drafts

- **Graph results (Table 5).** The rows for `import_dependence` and `top_k_incoming` did not match the results files. The correct values put `import_dependence` within 0.045 of the identity graph at every horizon. Earlier drafts gave gaps of up to 0.19.
- **Significance counts (Table 7).** Earlier drafts reported seeds with significant wins over ARIMA. There are none.
- **Trade graphs.** The self-loop error in Section 3.3 was not known.
- **BVAR.** It was described as a VAR with a Minnesota prior, and its validation error and interval width did not come from a validation run.
- **Model description.** Earlier drafts mentioned an attention mechanism, four inputs for every model, three partners in `top_k_incoming`, 1,000 bootstrap draws and an initial window of 14 quarters.
- **Sample size.** Earlier drafts reported 170 observations per country. That figure counts each quarter once per horizon.
- **References.** Four references that could not be verified were removed, and the authors of Kawamoto et al. (2018) were corrected.

# References

Atkeson, A., and Ohanian, L. E. (2001). Are Phillips curves useful for forecasting inflation? *Federal Reserve Bank of Minneapolis Quarterly Review*, 25(1), 2--11.

Auer, R. A., Levchenko, A. A., and Sauré, P. (2019). International inflation spillovers through input linkages. *Review of Economics and Statistics*, 101(3), 507--521.

Bańbura, M., Giannone, D., and Reichlin, L. (2010). Large Bayesian vector autoregressions. *Journal of Applied Econometrics*, 25(1), 71--92.

Benjamini, Y., and Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289--300.

Canova, F., and Ciccarelli, M. (2013). Panel vector autoregressive models: A survey. *Advances in Econometrics*, 32, 205--246.

Ciccarelli, M., and Mojon, B. (2010). Global inflation. *Review of Economics and Statistics*, 92(3), 524--535.

Dewachter, H., Houssa, R., and Toffano, P. (2012). Spatial propagation of macroeconomic shocks in Europe. *Review of World Economics*, 148(2), 377--402.

Diebold, F. X., and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business and Economic Statistics*, 13(3), 253--263.

Faust, J., and Wright, J. H. (2013). Forecasting inflation. In G. Elliott and A. Timmermann (Eds.), *Handbook of Economic Forecasting* (Vol. 2, pp. 2--56). Elsevier.

Giannone, D., Lenza, M., and Primiceri, G. E. (2015). Prior selection for vector autoregressions. *Review of Economics and Statistics*, 97(2), 436--451.

Goulet Coulombe, P., Leroux, M., Stevanovic, D., and Surprenant, S. (2022). How is machine learning useful for macroeconomic forecasting? *Journal of Applied Econometrics*, 37(5), 920--964.

Harvey, D., Leybourne, S., and Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281--291.

Hewamalage, H., Bergmeir, C., and Bandara, K. (2021). Recurrent neural networks for time series forecasting: Current status and future directions. *International Journal of Forecasting*, 37(1), 388--427.

Kabukçuoğlu, A., and Martínez-García, E. (2018). Inflation as a global phenomenon: Some implications for inflation modeling and forecasting. *Journal of Economic Dynamics and Control*, 87, 46--73.

Kawamoto, T., Tsubaki, M., and Obuchi, T. (2018). Mean-field theory of graph neural networks in graph partitioning. *Advances in Neural Information Processing Systems*, 31.

Kipf, T. N., and Welling, M. (2017). Semi-supervised classification with graph convolutional networks. *International Conference on Learning Representations*.

Li, Y., Yu, R., Shahabi, C., and Liu, Y. (2018). Diffusion convolutional recurrent neural network: Data-driven traffic forecasting. *International Conference on Learning Representations*.

Litterman, R. B. (1986). Forecasting with Bayesian vector autoregressions: Five years of experience. *Journal of Business and Economic Statistics*, 4(1), 25--38.

Makridakis, S., Spiliotis, E., and Assimakopoulos, V. (2018). Statistical and machine learning forecasting methods: Concerns and ways forward. *PLOS ONE*, 13(3), e0194889.

Martin, F., and Crespo Cuaresma, J. (2017). Weighting schemes in global VAR modelling: A forecasting exercise. *Letters in Spatial and Resource Sciences*, 10(1), 45--56.

Medeiros, M. C., Vasconcelos, G. F. R., Veiga, Á., and Zilberman, E. (2021). Forecasting inflation in a data-rich environment: The benefits of machine learning methods. *Journal of Business and Economic Statistics*, 39(1), 98--119.

Nason, G. P., and Palasciano, H. A. (2025). Forecasting UK consumer price inflation with RaGNAR: Random generalised network autoregressive processes. arXiv:2505.04423.

Pesaran, M. H., Schuermann, T., and Weiner, S. M. (2004). Modeling regional interdependencies using a global error-correcting macroeconometric model. *Journal of Business and Economic Statistics*, 22(2), 129--162.

Stark, T., and Croushore, D. (2002). Forecasting with a real-time data set for macroeconomists. *Journal of Macroeconomics*, 24(4), 507--531.

Stock, J. H., and Watson, M. W. (2007). Why has US inflation become harder to forecast? *Journal of Money, Credit and Banking*, 39(s1), 3--33.

Wu, Z., Pan, S., Chen, F., Long, G., Zhang, C., and Yu, P. S. (2021). A comprehensive survey on graph neural networks. *IEEE Transactions on Neural Networks and Learning Systems*, 32(1), 4--24.
