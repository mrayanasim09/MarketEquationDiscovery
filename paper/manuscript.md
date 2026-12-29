---
title: "Do Trade Networks Help Graph Neural Networks Forecast Inflation? Evidence from 20 European Union Countries"
author:
  - name: Rayyan Asim
    affiliation: Independent Researcher
    email: mrayanasim09@gmail.com
    orcid: 0009-0005-7280-730X
date: "2026-12-29"
abstract: |
  We test whether bilateral trade networks help graph neural networks (GNNs) forecast quarterly consumer price inflation in 20 European Union countries. Two GNNs, a graph convolutional network (GCN) and a graph network with an LSTM, forecast one, two and four quarters ahead from origins between 2017Q1 and 2025Q3. Each is run on five trade graphs, a graph with shuffled trade values, a graph with equal weights, and a control graph that removes all links between countries. No trade graph has a lower mean absolute error than the control in either network at any horizon. The differences are 0.45 to 0.66 percentage points for the GCN and 0.02 to 0.10 for the other network, and none is statistically significant. The GCN's higher errors with trade graphs come mostly from eight forecast origins with high inflation in 2022 and 2023. Trade weights beat equal weights significantly in 4 of 30 comparisons, by at most 0.023 points. Neither GNN differs significantly from any of eight other models, including ARIMA and a constant forecast of 2%. We find no evidence that trade links improve these forecasts. The confidence intervals are too wide to conclude that the links are harmful.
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

A price increase in one country raises import costs in the countries that buy from it. A forecast that uses only a country's own data misses this link. Graph neural networks (GNNs) can represent it directly. Countries are nodes, trade flows are weighted edges, and each country's forecast can use the recent inflation of its trading partners.

A GNN that forecasts well is not evidence that the trade network matters. The same network also contains a nonlinear layer, a set of input features and, in some designs, a recurrent model of time. To separate these, a GNN must be compared with itself after the trade links are removed. We make that comparison by setting every link between countries to zero, which leaves the architecture unchanged and removes all cross-country information.

We ask three questions:

1.  Do GNNs forecast quarterly inflation in EU countries more accurately than ARIMA, exponential smoothing, vector autoregressions, a factor model, ridge regression and gradient boosting?
2.  Does a trade graph lower the error of a GNN relative to the same network without links?
3.  Do trade weights do better than equal weights?

The study covers 20 EU member states and quarterly data from 2011Q1 to 2025Q4. The models use only past inflation, energy prices and simple functions of inflation and trade. The results may not carry over to monthly data, other countries or richer predictors.

The benchmark contains 14 models, eight graphs, three horizons and 20 seeds, which gives 39,289 combinations of model, graph, seed, horizon and forecast origin, and 785,780 country forecasts.

No GNN is significantly better than any model we test it against (question 1). Every trade graph has a higher average error than the same network without trade links (question 2). Trade weights have a small advantage over equal weights in one network at one horizon (question 3). These results replace those in earlier drafts, which contained several errors. Section 4.6 and the Appendix describe them.

# 2. Related literature

## 2.1 Inflation forecasting

Simple forecasts of inflation are hard to beat. Atkeson and Ohanian (2001) find that Phillips-curve forecasts of US inflation do no better than a naive one, and Stock and Watson (2007) show that US inflation became harder to forecast relative to simple univariate models. Faust and Wright (2013) review the wider evidence.

Vector autoregressions use several series at once but have many parameters in large panels. Bayesian shrinkage reduces that problem (Bańbura et al., 2010; Giannone et al., 2015). Medeiros et al. (2021) find that machine learning methods, random forests in particular, improve US inflation forecasts when many predictors are available. Goulet Coulombe et al. (2022) attribute much of the gain from machine learning in macroeconomic forecasting to nonlinearity.

Evidence on neural networks is mixed. Makridakis et al. (2018) find that statistical methods outperform machine learning methods on a large set of monthly series. Hewamalage et al. (2021) conclude that recurrent networks are competitive in many situations but do not win everywhere. Two recent studies forecast inflation for panels of countries. Medeiros et al. (2026) find that random forests and neural networks are very competitive in a large panel, and that global and regional inflation factors improve the forecasts. Angelopoulos et al. (2026) use quarterly data for 20 euro-area countries, close to our panel, and report that a pooled neural network beats their benchmarks in almost all countries and horizons.

## 2.2 Cross-country inflation and trade

Ciccarelli and Mojon (2010) find that a common factor accounts for nearly 70% of the variance of inflation in 22 OECD countries. Auer et al. (2019) study producer prices and attribute half of their global component to international input linkages. Dewachter et al. (2012) estimate a spatial VAR for 11 European countries and find spillovers in inflation, output and interest rates. Their results are similar for weights based on borders, distance and trade.

The global VAR of Pesaran et al. (2004) links each country to a weighted average of foreign variables, usually with trade weights. It is the closest linear counterpart to a GNN on a trade graph. We do not estimate one. Our cross-country linear models are a VAR, a ridge-shrinkage VAR and a dynamic factor model, and none of them uses trade weights. Panel VARs are a further alternative (Canova and Ciccarelli, 2013).

Two forecasting studies compare trade weights with other weights. Martin and Crespo Cuaresma (2017) find that global VARs with trade weights forecast worse than versions with financial or distance weights. Kabukçuoğlu and Martínez-García (2018) find that foreign inflation improves inflation forecasts for 14 advanced economies, and that no weighting scheme does consistently better than equal weights. Nason and Palasciano (2026) forecast UK consumer prices with network autoregressions built on randomly generated networks and report gains over standard benchmarks. A useful forecast from a network model is therefore not evidence for the particular network used. Nason and Wei (2022) use the same class of model with networks built from export data to forecast purchasing managers' indices. Their models have a much lower squared error than a vector autoregression, but the best of them is only slightly better than separate autoregressions for each country.

## 2.3 Graph neural networks

A graph convolutional network averages the features of a node's neighbours, with weights from an adjacency matrix, and passes the result through a learned layer (Kipf and Welling, 2017). Spatio-temporal versions add a recurrent or convolutional model of time (Li et al., 2018; Wu et al., 2021). Kawamoto et al. (2018) analyse an untrained GNN and ask how much of its performance on graph partitioning comes from the architecture and how much from training. We ask a related question about forecasting: how much comes from the architecture and how much from the edges.

Removing the edges is an established check in other fields. Kirschstein and Sun (2024) forecast river discharge and find that a GNN does not benefit from the river network. Campagne et al. (2026) compare electricity-load GNNs with the same networks without edges and with rewired edges, and find that the edges do not account for most of the gain over node-specific models in any of three datasets. We apply the same check to trade links and inflation.

## 2.4 Why trade links might help

If country $i$ imports from country $j$, higher prices in $j$ raise costs in $i$, and the effect should grow with $j$'s share of $i$'s imports. Input-output linkages can pass the same shock on to further countries with a delay. A factor model captures shocks that are common to all countries but gives them no bilateral structure. This paper tests a GNN with import-share weights, which lets each country respond to its own suppliers.

# 3. Data

## 3.1 Countries and variables

The panel covers Austria (AUT), Belgium (BEL), Bulgaria (BGR), Croatia (HRV), Cyprus (CYP), Czechia (CZE), Denmark (DNK), Estonia (EST), Finland (FIN), France (FRA), Germany (DEU), Greece (GRC), Hungary (HUN), Ireland (IRL), Italy (ITA), Latvia (LVA), Lithuania (LTU), Luxembourg (LUX), Malta (MLT) and the Netherlands (NLD). These are the first 20 EU members in alphabetical order. The trade data collected for this study stop there, so the selection has no economic basis. Poland, Portugal, Romania, Slovakia, Slovenia, Spain and Sweden are missing, both as countries to forecast and as trading partners. Trade with countries outside the EU is missing too. The import shares below are therefore shares of imports from the other 19 countries, not of all imports.

The target is the year-over-year percentage change in the quarterly average of the harmonised index of consumer prices (HICP), from Eurostat. The models use the following inputs:

- **Inflation:** the country's own year-over-year HICP inflation.
- **Energy inflation:** the year-over-year change in the HICP for electricity, gas and other fuels (COICOP 04.5).
- **Inflation volatility:** the standard deviation of the country's inflation over the last four quarters.
- **Trade exposure:** total exports to, and total imports from, the other 19 countries, in euros.

Ridge regression, gradient boosting and the MLP use all five values. The LSTM, the TCN and both GNNs use inflation and energy inflation only. The time-series models use inflation only, and the constant forecast uses no data.

**Table 1: Year-over-year HICP inflation, 2011Q1--2025Q4 (percent)**

<!-- table 1 -->

| Country | Quarters | Mean | Std. dev. | Min | Max |
| :--- | ---: | ---: | ---: | ---: | ---: |
| AUT | 60 | 2.96 | 2.39 | 0.62 | 11.09 |
| DEU | 60 | 2.41 | 2.34 | -0.60 | 10.81 |
| EST | 60 | 4.30 | 5.14 | -1.44 | 24.14 |
| FRA | 60 | 1.90 | 1.78 | -0.24 | 7.00 |
| GRC | 60 | 1.47 | 2.88 | -2.22 | 11.54 |
| HUN | 60 | 4.66 | 5.51 | -0.95 | 25.88 |
| ITA | 60 | 2.02 | 2.63 | -0.39 | 12.50 |
| NLD | 60 | 2.67 | 2.87 | -0.47 | 14.11 |
| All 20 countries, pooled | 1200 | 2.62 | 3.44 | -2.32 | 25.88 |

<!-- end table 1 -->

*Notes: Eight of the 20 countries are shown. Source: Eurostat.*

All data are final revised releases, so the exercise is not a real-time evaluation (Stark and Croushore, 2002).

## 3.2 Sample

Quarterly inflation is available from 2011Q1 because the source files start in 2010 and a year-over-year change needs four earlier quarters. The learned models need four quarters of input, so their first training origin is 2012Q1. Forecasts are evaluated at origins from 2017Q1 to 2025Q3: 35 origins at $h = 1$, 34 at $h = 2$ and 32 at $h = 4$. Origins from 2015Q1 to 2016Q4 are used to set the width of the prediction intervals (Section 4.4).

## 3.3 Graphs

Monthly bilateral exports from Eurostat Comext are summed to quarters. For each quarter this gives the value in euros of exports from each country to every other. Table 2 lists the eight graphs built from these matrices. Each is row-normalised, so the weights that a country places on the others sum to 1. The diagonal is zero, because a country's own inputs enter the networks through separate parameters (Section 4.3).

**Table 2: Graphs**

| Graph | Weight that country $i$ places on country $j$ |
|:---|:----------------------------------------------------|
| `import_share` | Imports of $i$ from $j$ |
| `export_share` | Exports from $i$ to $j$ |
| `undirected` | Imports plus exports between $i$ and $j$ |
| `log_trade` | $\log(1 + \text{imports of } i \text{ from } j)$ |
| `top_k_incoming` | Imports of $i$ from $j$, kept only for the five largest suppliers of $i$ |
| `degree_preserving_random` | Import values shuffled at random among existing links |
| `uniform` | The same weight for every other country |
| `identity_no_trade` | None; each country uses only its own inputs |

The first five are trade graphs, and `import_share` is the channel described in Section 2.4. The other three are controls. `identity_no_trade` removes all information about other countries. `uniform` keeps that information but ignores trade, so it shows whether a gain comes from the trade weights or from the average of the other countries. `degree_preserving_random` keeps the distribution of trade values and breaks their link to country pairs.

Nearly every pair of countries trades: 99.5% of the possible links are above zero. The graphs therefore differ in the weights on the links and hardly at all in which links exist, except for `top_k_incoming`. The weights also matter less than one might expect. Averaged over a country's partners, inflation weighted by import shares and inflation with equal weights have a correlation of 0.98. The remaining 0.5% of links (121 of 24,320 pairs and quarters, mostly between small countries) have no complete trade figure, and we treat them as zero.

## 3.4 Files

| File | Rows | SHA-256 (first 16 characters) |
|:---|---:|:---|
| `forecasts.parquet` | 785,780 | `e683aedd9b09e48a` |
| `calibration_forecasts.parquet` | 132,260 | `faa2c7a5628cb7a5` |
| `metrics.parquet` | 9,336 | `c934ecaec25b51bb` |
| `tests.parquet` | 462 | `59d92e0f3b55e3f6` |

# 4. Methods

## 4.1 Evaluation design

The evaluation is pseudo-out-of-sample with an expanding window. At origin $t$ every model sees data up to quarter $t-1$, both as inputs and as training targets, and forecasts inflation in quarter $t+h$ for $h = 1, 2, 4$. The label $h = 1$ therefore refers to a target two quarters after the last observed inflation rate.

Every model is re-estimated at every origin. At the first test origin the learned models have 19 training quarters at $h = 1$, 18 at $h = 2$ and 16 at $h = 4$, each with 20 countries. By the last origin these grow to 53, 51 and 47.

No model was tuned. Each has a single configuration, fixed before the run (Table 3).

## 4.2 Models

**Table 3: Model configurations**

| Group | Model | Configuration |
|:---|:---|:---------------------------------------|
| Time series | Constant 2% | Forecasts 2% for every country and quarter |
| | Persistence | Last observed inflation rate |
| | ARIMA | AR($p$) with a constant, $p \le 4$ chosen by AIC |
| | ETS | Additive errors, no trend, no seasonality |
| | VAR | Lag 1, 20 countries |
| | Shrinkage VAR | Lag 1, 20 countries, ridge penalty 1.0 |
| | Dynamic Factor | One factor with one lag, standardised series |
| Regression | Ridge | Penalty 1.0, standardised inputs |
| | Gradient Boosting | 100 iterations, learning rate 0.05, L2 penalty 1.0 |
| Neural, no graph | MLP | 1 hidden layer |
| | LSTM | 1 layer, four quarters of input |
| | TCN | 2 convolutions, four quarters of input |
| Graph | GCN | 1 graph convolution, one quarter of input |
| | Temporal Graph | 1 graph convolution and an LSTM, four quarters of input |

The five neural and graph models have hidden size 16. They are trained on all available data at once for 30 steps of the Adam optimiser at a learning rate of 0.01. They range from 97 parameters (GCN) to 2,273 (Temporal Graph), and each is trained with 20 random seeds (42 to 61). They all share these settings, so none is tuned to its best performance.

The shrinkage VAR pulls its slope coefficients towards zero, not towards a random walk, so it differs from a VAR with a Minnesota prior (Litterman, 1986). All linear models have an unpenalised constant. If a time-series model cannot be fitted, the code uses the persistence forecast and records it. This did not happen in the reported run.

## 4.3 Graph models

The GCN applies one graph convolution to the latest available inputs:

$$\mathbf{H} = \mathrm{ReLU}\!\left(\mathbf{X}\mathbf{W}_{\text{own}} + \mathbf{A}\mathbf{X}\mathbf{W}_{\text{others}}\right), \qquad \hat{\mathbf{y}} = \mathbf{H}\mathbf{v},$$

where $\mathbf{A}$ is the row-normalised graph, $\mathbf{X}$ holds inflation and energy inflation for the 20 countries, and $\mathbf{W}_{\text{own}}$, $\mathbf{W}_{\text{others}}$ and $\mathbf{v}$ are learned. Constants are omitted from the notation. This differs from the layer of Kipf and Welling (2017), which uses the same weights for a node and its neighbours. Separate weights ensure that no graph can remove a country's own history.

The Temporal Graph model applies the same convolution to each of the last four quarters, using the trade graph of that quarter, and passes the sequence for each country to an LSTM. A linear layer turns the final LSTM state into the forecast.

With `identity_no_trade`, $\mathbf{A} = \mathbf{0}$. The GCN then becomes a pooled neural network on each country's own inputs, and the Temporal Graph model becomes a pooled LSTM with an extra input layer. Everything else, including the random starting weights for a given seed, stays the same.

## 4.4 Prediction intervals

Intervals are normal and centred on the point forecast. Each combination of model, graph and horizon has one standard deviation, equal to its root mean squared error at the calibration origins. Only origins whose outcome falls before 2017Q1 are used, which leaves seven at $h = 1$, six at $h = 2$ and four at $h = 4$.

## 4.5 Statistical tests

The loss is the absolute error, averaged over countries and seeds at each origin. Each comparison is therefore one test on 32 to 35 loss differences. We use the test of Diebold and Mariano (1995) with the small-sample correction of Harvey et al. (1997). The variance uses Bartlett weights with $h$ lags, because the target is $h+1$ quarters after the last observed inflation rate. Each autocovariance at lag $k$ is divided by $n-k$. Dividing by $n$, the more common form, changes no p-value by more than 0.023 and leaves the same tests significant. Confidence intervals are at the 95% level and use the standard error of the same test with a $t$ distribution. The result files also hold percentile intervals from a moving-block bootstrap. We do not report them, because the loss differences are strongly skewed and those intervals are too narrow on the side that favours trade links.

The network without links is nested in the network with links. In a finite sample the larger model pays for estimating weights that may be zero, so its forecasts can be worse even if the links carry information (Clark and West, 2007). Our tests compare forecast accuracy as it was achieved. They do not test whether the true weights on other countries are zero.

There are two families of tests:

- **Primary (78 tests):** each GNN on each graph against the same GNN on `identity_no_trade` and on `uniform`.
- **Secondary (384 tests):** each GNN on each graph against eight other models: the constant 2% forecast, ARIMA, ETS, Dynamic Factor, Ridge, Gradient Boosting, LSTM and TCN.

P-values are adjusted within each family with the method of Benjamini and Hochberg (1995) at a 5% rate. We call a result significant if its adjusted p-value is below 0.05.

## 4.6 Status of the design

The test period was already known. Earlier drafts reported a run over the same period, and we had seen its results when we corrected the design. The constant 2% forecast was added after we saw that it did well at $h = 4$. The graphs, models, tests and test families were fixed in a protocol, and the code committed, before we looked at any comparison between graphs in the corrected benchmark.

The benchmark was run in full twice. During the first run, before reading its results, we found that the random graphs of neighbouring seeds were not independent. We read those results before making the second, corrected run. Only the forecasts on `degree_preserving_random` changed, and the same tests are significant in both runs. All results below come from the second run.

# 5. Results

## 5.1 GNNs against other models

**Table 4: MAE and RMSE by model (percentage points)**

<!-- table 4 -->

| Model | MAE h=1 | MAE h=2 | MAE h=4 | RMSE h=1 | RMSE h=2 | RMSE h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARIMA | **1.699** | 2.494 | 3.716 | **2.736** | 4.156 | 6.377 |
| Persistence | 1.783 | 2.507 | 3.566 | 2.901 | **4.034** | 5.663 |
| ETS | 1.783 | 2.508 | 3.566 | 2.901 | 4.035 | 5.664 |
| Dynamic Factor | 1.950 | **2.419** | **2.574** | 3.413 | 4.174 | **4.532** |
| GCN (no trade) | 1.981 | 2.855 | 3.673 | 3.360 | 4.982 | 5.992 |
| MLP | 1.993 | 2.985 | 3.875 | 3.265 | 5.107 | 6.270 |
| Temporal Graph (no trade) | 2.067 | 2.420 | 2.859 | 3.709 | 4.226 | 4.830 |
| TCN | 2.197 | 3.148 | 3.493 | 3.883 | 5.554 | 5.523 |
| LSTM | 2.265 | 2.571 | 2.995 | 3.905 | 4.416 | 4.945 |
| Ridge | 2.288 | 3.513 | 4.480 | 3.809 | 5.839 | 6.919 |
| Gradient Boosting | 2.327 | 3.395 | 4.024 | 3.824 | 5.232 | 5.815 |
| Shrinkage VAR | 2.357 | 3.908 | 6.492 | 3.584 | 6.102 | 10.625 |
| Constant 2% | 2.478 | 2.528 | 2.631 | 4.344 | 4.405 | 4.532 |
| VAR | 3.046 | 5.174 | 8.973 | 4.524 | 7.923 | 14.088 |

<!-- end table 4 -->

*Notes: Neural and graph models are averaged over 20 seeds. GNNs use `identity_no_trade`. Lowest value in each column in bold.*

At $h = 1$, ARIMA has the lowest MAE (1.699), followed by persistence and ETS (1.783). The two GNNs are fifth and seventh. At $h = 2$ the dynamic factor model (2.419) and the Temporal Graph model (2.420) are level. At $h = 4$ the dynamic factor model is first (2.574), the constant 2% forecast second (2.631) and the Temporal Graph model third (2.859).

The GNNs in Table 4 use no trade links. With a trade graph their errors are higher (Section 5.2).

None of the 384 secondary tests is significant, in either direction. The smallest adjusted p-value is 0.19, for the Temporal Graph model without trade links against the LSTM at $h = 1$, where its MAE is lower by 0.198. The Temporal Graph model's MAE at $h = 4$ is 23% below that of ARIMA, but this difference is not significant either. Figure 1 shows the errors and their range over seeds. The GCN and the MLP depend strongly on the seed: the GCN's MAE at $h = 1$ runs from 1.66 to 2.33.

![Mean absolute error by model and horizon. GNNs use `identity_no_trade`. Lines show the range over 20 seeds.](paper/figures/model_errors.png){#fig:model_errors width=95%}

## 5.2 Trade graphs against no trade links

**Table 5: MAE by graph (percentage points)**

<!-- table 5 -->

| Graph | GCN h=1 | GCN h=2 | GCN h=4 | Temporal h=1 | Temporal h=2 | Temporal h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `identity_no_trade` | **1.981** | **2.855** | **3.673** | **2.067** | **2.420** | **2.859** |
| `import_share` | 2.442 | 3.514 | 4.155 | 2.087 | 2.450 | 2.926 |
| `export_share` | 2.430 | 3.496 | 4.134 | 2.089 | 2.450 | 2.923 |
| `undirected` | 2.440 | 3.508 | 4.151 | 2.088 | 2.450 | 2.926 |
| `log_trade` | 2.432 | 3.497 | 4.171 | 2.102 | 2.470 | 2.962 |
| `top_k_incoming` | 2.440 | 3.512 | 4.124 | 2.087 | 2.449 | 2.916 |
| `degree_preserving_random` | 2.436 | 3.482 | 4.127 | 2.111 | 2.475 | 2.949 |
| `uniform` | 2.425 | 3.486 | 4.154 | 2.104 | 2.472 | 2.963 |

<!-- end table 5 -->

*Notes: Averages over 20 seeds. Temporal is the Temporal Graph model. Lowest value in each column in bold.*

The graph without links between countries has the lowest MAE in every column of Table 5. Table 6 gives the differences and tests. All 42 differences are positive, so the average error is higher with every graph than without links, but none is significant.

**Table 6: Difference in MAE from `identity_no_trade`, with adjusted p-value**

<!-- table 6 -->

| Graph | GCN h=1 | GCN h=2 | GCN h=4 | Temporal h=1 | Temporal h=2 | Temporal h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `import_share` | +0.462 (0.45) | +0.659 (0.45) | +0.482 (0.45) | +0.020 (0.45) | +0.030 (0.45) | +0.067 (0.45) |
| `export_share` | +0.449 (0.45) | +0.641 (0.45) | +0.462 (0.45) | +0.021 (0.45) | +0.030 (0.45) | +0.064 (0.47) |
| `undirected` | +0.459 (0.45) | +0.653 (0.45) | +0.478 (0.45) | +0.021 (0.45) | +0.030 (0.45) | +0.067 (0.45) |
| `log_trade` | +0.451 (0.45) | +0.641 (0.45) | +0.498 (0.45) | +0.035 (0.45) | +0.050 (0.45) | +0.103 (0.45) |
| `top_k_incoming` | +0.460 (0.45) | +0.657 (0.45) | +0.451 (0.45) | +0.020 (0.45) | +0.029 (0.45) | +0.058 (0.58) |
| `degree_preserving_random` | +0.456 (0.45) | +0.627 (0.45) | +0.454 (0.45) | +0.044 (0.35) | +0.055 (0.35) | +0.091 (0.45) |
| `uniform` | +0.445 (0.45) | +0.631 (0.45) | +0.482 (0.45) | +0.037 (0.45) | +0.052 (0.45) | +0.105 (0.45) |

<!-- end table 6 -->

*Notes: Percentage points; positive values mean a higher error than without links. Adjusted p-values in brackets.*

For the GCN, the MAE is 0.45 to 0.66 points higher with the five trade graphs, or 12% to 23%. The confidence intervals are wide: for `import_share` at $h = 1$ the interval runs from $-0.26$ to 1.18. For the Temporal Graph model it is 0.02 to 0.10 points higher, or 1% to 4%.

The two networks differ in how much these tests can show. For `import_share`, the smallest difference that a 5% test would detect with 80% probability, before any adjustment for multiple tests, is 1.02, 1.72 and 1.32 points for the GCN at $h = 1, 2, 4$. That is 36% to 60% of its MAE, so the GCN tests say little about gains of a realistic size. For the Temporal Graph model it is 0.06, 0.08 and 0.20 points, or 3% to 7%. Across the five trade graphs, the intervals for this model rule out gains of more than 0.02, 0.03 and 0.10 points (Figure 2). For the GCN they include gains of up to 0.56 points.

![Difference in MAE between each graph and `identity_no_trade`, with 95% confidence intervals. The two rows use different scales.](paper/figures/graph_differences.png){#fig:graph_differences width=95%}

## 5.3 Trade weights against equal weights

**Table 7: Difference in MAE from `uniform`, with adjusted p-value**

<!-- table 7 -->

| Graph | GCN h=1 | GCN h=2 | GCN h=4 | Temporal h=1 | Temporal h=2 | Temporal h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `import_share` | +0.017 (0.76) | +0.028 (0.76) | +0.000 (1.00) | -0.017 (0.45) | **-0.023 (0.04)** | -0.037 (0.45) |
| `export_share` | +0.004 (0.86) | +0.010 (0.76) | -0.020 (0.52) | -0.015 (0.35) | **-0.022 (0.04)** | -0.041 (0.45) |
| `undirected` | +0.015 (0.76) | +0.022 (0.76) | -0.003 (0.95) | -0.016 (0.45) | **-0.023 (0.04)** | -0.037 (0.45) |
| `log_trade` | +0.007 (0.45) | +0.010 (0.52) | +0.016 (0.50) | -0.002 (0.14) | **-0.002 (0.04)** | -0.002 (0.68) |
| `top_k_incoming` | +0.015 (0.82) | +0.026 (0.81) | -0.030 (0.59) | -0.017 (0.45) | -0.024 (0.45) | -0.047 (0.45) |
| `degree_preserving_random` | +0.011 (0.71) | -0.004 (0.92) | -0.028 (0.45) | +0.007 (0.45) | +0.002 (0.72) | -0.014 (0.45) |

<!-- end table 7 -->

*Notes: Percentage points; negative values mean a lower error than with equal weights. Adjusted p-values in brackets; bold if below 0.05.*

For the GCN, no graph differs significantly from equal weights. For the Temporal Graph model, all five trade graphs have a lower MAE than equal weights at every horizon, and four of the differences at $h = 2$ are significant. They are small. The largest significant one is 0.023 points, about 1% of the MAE, and its adjusted p-value is 0.044. The four tests share the same comparator and similar graphs, so they are close to one result and should not be counted as four.

This suggests that trade weights carry a little information that equal weights do not. It does not make trade links useful for forecasting here, because the same four graphs still have a higher MAE than the network without links.

## 5.4 The inflation surge

The following analysis was not part of the protocol. We split the origins by the last average inflation rate known to the models. It was above 5% at eight origins, 2022Q1 to 2023Q4.

At those origins the GCN's MAE is higher with `import_share` than without links by 1.91, 2.72 and 1.85 points at $h = 1, 2, 4$. At all other origins the difference is 0.02 to 0.03. Figure 3 shows that at $h = 1$ nearly all of the difference comes from three origins near the peak, 2022Q3 to 2023Q1. At this horizon the GCN forecast too much inflation at the eight origins, by 4.8 points on average with `import_share` and by 1.3 points without links. The `uniform` and `degree_preserving_random` graphs show the same pattern, so it does not come from the trade weights.

For the Temporal Graph model, `import_share` makes little difference in either period at $h = 1$ and $h = 2$: between $-0.01$ and 0.04 points. At $h = 4$ the MAE is higher by 0.20 points at the eight origins and by 0.02 at the others.

![Top: average inflation in the last quarter known at each origin. Bottom: MAE with `import_share` minus MAE with `identity_no_trade` at $h = 1$.](paper/figures/gap_over_time.png){#fig:gap width=75%}

## 5.5 Prediction intervals

**Table 8: CRPS and coverage of 80% intervals**

<!-- table 8 -->

| Model | CRPS h=1 | CRPS h=2 | CRPS h=4 | Cov-80 h=1 | Cov-80 h=2 | Cov-80 h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| ARIMA | **1.436** | 2.172 | 3.294 | 0.541 | 0.496 | 0.480 |
| Persistence | 1.538 | 2.224 | 3.227 | 0.499 | 0.425 | 0.398 |
| ETS | 1.539 | 2.225 | 3.227 | 0.497 | 0.425 | 0.398 |
| Dynamic Factor | 1.619 | **2.042** | 2.166 | 0.699 | 0.687 | 0.705 |
| GCN (no trade) | 1.708 | 2.556 | 3.305 | 0.446 | 0.393 | 0.355 |
| MLP | 1.717 | 2.677 | 3.513 | 0.445 | 0.379 | 0.338 |
| Temporal Graph (no trade) | 1.801 | 2.131 | 2.512 | 0.491 | 0.439 | 0.428 |
| TCN | 1.942 | 2.839 | 3.104 | 0.479 | 0.423 | 0.378 |
| LSTM | 1.970 | 2.264 | 2.634 | 0.442 | 0.424 | 0.411 |
| Ridge | 2.034 | 3.232 | 4.138 | 0.441 | 0.349 | 0.294 |
| Gradient Boosting | 2.051 | 3.077 | 3.617 | 0.440 | 0.374 | 0.306 |
| Shrinkage VAR | 2.008 | 3.507 | 6.012 | 0.440 | 0.357 | 0.369 |
| Constant 2% | 2.025 | 2.066 | **2.153** | 0.749 | 0.743 | 0.725 |
| VAR | 2.383 | 4.050 | 7.162 | 0.864 | 0.750 | 0.819 |

<!-- end table 8 -->

*Notes: CRPS is the continuous ranked probability score; lower is better. Cov-80 is the share of outcomes inside the 80% interval. Neural and graph models are averaged over 20 seeds, and GNNs use `identity_no_trade`.*

The CRPS ranking is close to the MAE ranking. The 80% intervals of every model except the VAR contain only 29% to 75% of outcomes. The widths were set on 2015 and 2016 origins, when inflation was low and stable, so they are too narrow for the errors of 2022. The VAR covers 75% to 86% because its errors, and so its intervals, were already large. Figure 4 shows both interval levels.

![Coverage of the 80% and 95% prediction intervals by model, averaged over horizons. Dashed lines mark the nominal rates.](paper/figures/interval_coverage.png){#fig:coverage width=90%}

# 6. Discussion

## 6.1 What the comparison shows

We find no evidence that trade links improve inflation forecasts from these networks. The network without links has the lower average error in every comparison. For the GCN, adding links changes the error far more than the choice between trade weights, shuffled weights and equal weights. For the Temporal Graph model both effects are small.

The two networks behave differently. The GCN's average error rises when it receives information about other countries, whatever the weights, and mostly when inflation is far above anything in its training data. Before 2021Q4, average inflation in the panel had never exceeded 3.3%. Forecasts at the peak therefore extrapolate, and the neighbour term gives the GCN a second input that rises with the common surge. The LSTM in the Temporal Graph model has bounded outputs, which may be why its forecasts do not overshoot. We have not tested either explanation.

There are at least three possible reasons why the links do not help, and this design cannot separate them. Own inflation and energy prices may already contain the information in partners' inflation. This would fit the finding of Ciccarelli and Mojon (2010) that much of inflation is common across countries. Spillovers that take place within a few months may be lost in quarterly averages. Trade values may be poor measures of price pass-through, which also depends on invoicing currency, market structure and the scope for substitution.

The small differences between weighting schemes agree with earlier work on linear models. Dewachter et al. (2012) obtain similar results with weights based on borders, distance and trade, and Kabukçuoğlu and Martínez-García (2018) find that no scheme does consistently better than equal weights.

## 6.2 Horizon

The models with the lowest errors at $h = 4$ are those that return to an average: the dynamic factor model, the constant forecast and the two networks with an LSTM. Their advantage comes mostly from the fall in inflation after 2022. At the four origins in 2023 their MAE is between 1.0 and 1.7, and that of every other model is above 5.5. The test period contains only one such episode, so the ranking at $h = 4$ may not hold elsewhere.

## 6.3 Limitations

1.  The corrected design was fixed after we had seen earlier results for the same period (Section 4.6). The results are not a test on unseen data.
2.  A single episode of high inflation has a large effect on average errors, and there are only 32 to 35 origins. The GCN tests could miss gains of a third of the MAE or more (Section 5.2).
3.  All neural and graph models share one configuration and take 30 optimiser steps, which may leave them undertrained. Tuning each of them could change the ranking and the effect of the links.
4.  The first forecasts rest on 16 to 19 quarters of data, few for a model with up to 2,273 parameters.
5.  We estimate no global VAR and no VAR with a Minnesota prior.
6.  The widths of the prediction intervals rest on four to seven origins with low inflation, and coverage is far below the nominal rate. The CRPS results are secondary.
7.  The data are final revised releases, so the study does not reproduce what a forecaster knew at the time.
8.  The 20 countries are an alphabetical cut of the EU, and the import shares leave out seven members and all countries outside the EU (Section 3.1). The results may differ for the full EU.
9.  The results apply to quarterly data, a small set of inputs and two network designs. They are about forecast accuracy and do not identify causes of inflation.

## 6.4 Next steps

Two extensions would address the main limitations. The first is to repeat the benchmark with all 27 EU members, with the design, the seasonal benchmark and the training settings fixed in advance. The second is a test on data that played no part in this work. Eurostat publishes HICP and bilateral trade for years before 2010, and a single hypothesis about import partners could be tested once on that period. Monthly data suit this better than quarterly data, because spillovers that last a few months are easier to see at that frequency.

# 7. Conclusion

Adding trade links to two graph neural networks did not improve their forecasts of EU inflation. In both networks and at all three horizons, the version without links had the lowest average error. The differences are not statistically significant, so the links may be harmless, but a gain of more than 0.08 percentage points in MAE lies outside all of our confidence intervals. Trade weights did slightly better than equal weights in one network at one horizon, by about 1% of the error.

Neither network was significantly more accurate than ARIMA, a dynamic factor model or a constant forecast of 2%.

An earlier run of this benchmark was misleading because a coding error removed each country's own history from most trade graphs. Studies that use GNNs on economic networks should compare each network with the same network without links and with equal weights, and check that every graph keeps each node's own inputs.

# Data and code availability

HICP and energy prices come from the Eurostat HICP database, and bilateral trade from Eurostat Comext. The code, configuration, raw and processed data are at <https://github.com/mrayanasim09/MarketEquationDiscovery>. The script `reproduce.sh` runs the benchmark reported here, which was produced by commit `5c5be77`. The result files are attached to the repository's v2.2.0 release, and Section 3.4 lists their hashes. A new run gives new hashes, because each file stores the time of the run.

An earlier and different version of this project is on SSRN: <https://doi.org/10.2139/ssrn.7009041>. It covered 23 economies with different data. Its abstract states that network spillovers dominate the forecasts for open emerging economies and advises central banks to track the structure of trade networks. The EU results in this paper give no support for that advice.

# Declarations

**Conflict of interest:** none. **Funding:** none.

**Use of generative AI:** Claude (Anthropic) was used in 2026 to write and revise the code, run the analysis, search the literature, and draft and edit the text. The author directed this work and is responsible for the content of the paper.

# Appendix: Corrections to earlier drafts

Earlier drafts reported a run (v2.1) with the following errors. All results in this paper come from a new run (v2.2) in which they are corrected.

- In six of seven trade graphs, a country's own inputs had almost no weight, because a self-loop of 1 was added to trade values in euros. Own and partner inputs now have separate parameters.
- Most graphs weighted export destinations although the argument is about import costs. All trade graphs except `export_share` and `undirected` now use imports.
- The learned models trained on one more quarter of inflation than the time-series models, and the GCN on three more origins than the other learned models. All models now have the same cutoff, and all learned models the same origins.
- The ridge model, the VAR with shrinkage and the dynamic factor model had no constant. The dynamic factor model failed at some origins and was replaced by persistence without a record.
- The interval widths were partly set with outcomes from 2017, inside the test period, and were the same at every horizon.
- Trade graphs were not tested against the control graph, and each of 20 seeds was tested separately. One draft reported seeds with significant wins over ARIMA; there were none.
- Drafts described a Minnesota prior, an attention mechanism and tuning that the code did not contain.
- Four references that could not be verified were removed, and the authors of Kawamoto et al. (2018) were corrected.

# References

Angelopoulos, G., Bragoudakis, Z., Dimitriou, D., and Tsioutsios, A. (2026). A new proposal for forecasting inflation in the Eurozone: A global model. *Journal of Forecasting*, 45(5), 2393--2425.

Atkeson, A., and Ohanian, L. E. (2001). Are Phillips curves useful for forecasting inflation? *Federal Reserve Bank of Minneapolis Quarterly Review*, 25(1), 2--11.

Auer, R. A., Levchenko, A. A., and Sauré, P. (2019). International inflation spillovers through input linkages. *Review of Economics and Statistics*, 101(3), 507--521.

Bańbura, M., Giannone, D., and Reichlin, L. (2010). Large Bayesian vector autoregressions. *Journal of Applied Econometrics*, 25(1), 71--92.

Benjamini, Y., and Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289--300.

Campagne, E., Amara-Ouali, Y., Goude, Y., Zehavi, I., and Kalogeratos, A. (2026). A diagnostic protocol for GNNs in electricity load forecasting: Separating parameter sharing from neighborhood access. *arXiv preprint* arXiv:2610.35074.

Canova, F., and Ciccarelli, M. (2013). Panel vector autoregressive models: A survey. *Advances in Econometrics*, 32, 205--246.

Ciccarelli, M., and Mojon, B. (2010). Global inflation. *Review of Economics and Statistics*, 92(3), 524--535.

Clark, T. E., and West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics*, 138(1), 291--311.

Coroneo, L., and Iacone, F. (2020). Comparing predictive accuracy in small samples using fixed-smoothing asymptotics. *Journal of Applied Econometrics*, 35(4), 391--409.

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

Kirschstein, N., and Sun, Y. (2024). The merit of river network topology for neural flood forecasting. *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235, 24713--24725.

Li, Y., Yu, R., Shahabi, C., and Liu, Y. (2018). Diffusion convolutional recurrent neural network: Data-driven traffic forecasting. *International Conference on Learning Representations*.

Litterman, R. B. (1986). Forecasting with Bayesian vector autoregressions: Five years of experience. *Journal of Business and Economic Statistics*, 4(1), 25--38.

Makridakis, S., Spiliotis, E., and Assimakopoulos, V. (2018). Statistical and machine learning forecasting methods: Concerns and ways forward. *PLOS ONE*, 13(3), e0194889.

Martin, F., and Crespo Cuaresma, J. (2017). Weighting schemes in global VAR modelling: A forecasting exercise. *Letters in Spatial and Resource Sciences*, 10(1), 45--56.

Medeiros, M. C., Schütte, E. C. M., and Soussi, T. S. (2026). Global inflation forecasting. *International Journal of Forecasting*, in press. <https://doi.org/10.1016/j.ijforecast.2026.09.003>

Medeiros, M. C., Vasconcelos, G. F. R., Veiga, Á., and Zilberman, E. (2021). Forecasting inflation in a data-rich environment: The benefits of machine learning methods. *Journal of Business and Economic Statistics*, 39(1), 98--119.

Nason, G. P., and Palasciano, H. A. (2026). Forecasting UK consumer price inflation with RaGNAR: Random generalised network autoregressive processes. *International Journal of Forecasting*, 42(1), 181--202.

Nason, G. P., and Wei, J. L. (2022). Quantifying the economic response to COVID-19 mitigations and death rates via forecasting purchasing managers' indices using generalised network autoregressive models with exogenous variables. *Journal of the Royal Statistical Society Series A*, 185(4), 1778--1792.

Pesaran, M. H., Schuermann, T., and Weiner, S. M. (2004). Modeling regional interdependencies using a global error-correcting macroeconometric model. *Journal of Business and Economic Statistics*, 22(2), 129--162.

Stark, T., and Croushore, D. (2002). Forecasting with a real-time data set for macroeconomists. *Journal of Macroeconomics*, 24(4), 507--531.

Stock, J. H., and Watson, M. W. (2007). Why has US inflation become harder to forecast? *Journal of Money, Credit and Banking*, 39(s1), 3--33.

Wu, Z., Pan, S., Chen, F., Long, G., Zhang, C., and Yu, P. S. (2021). A comprehensive survey on graph neural networks. *IEEE Transactions on Neural Networks and Learning Systems*, 32(1), 4--24.
