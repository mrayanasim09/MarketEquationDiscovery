---
title: "Do Trade Networks Help Graph Neural Networks Forecast Inflation? Evidence from 27 European Union Countries"
author:
  - name: Rayyan Asim
    affiliation: Independent Researcher
    email: mrayanasim09@gmail.com
    orcid: 0009-0005-7280-730X
date: "2026-12-30"
abstract: |
  We test whether bilateral trade networks help graph neural networks (GNNs) forecast quarterly consumer price inflation in the 27 European Union countries. Two GNNs, a graph convolutional network (GCN) and a graph network with an LSTM, forecast one, two and four quarters ahead from origins between 2017Q1 and 2025Q3. Each is run on five trade graphs, a graph with shuffled trade values, a graph with equal weights, and a control graph that removes all links between countries. No trade graph has a lower mean absolute error than the control in either network at any horizon. The differences are 0.41 to 0.66 percentage points for the GCN and 0.02 to 0.14 for the other network, and none is statistically significant. Trade weights beat equal weights by about 1% of the error in one network at one horizon, but this gain disappears when the network is trained differently. A simple seasonal forecast has the lowest error at every horizon. We find no evidence that trade links improve these forecasts. For the GCN the confidence intervals are wide and do not rule out sizeable gains or losses.
keywords:
  - inflation forecasting
  - graph neural networks
  - trade networks
  - ablation study
  - forecast evaluation
  - European Union
jel: "C32, C33, C53, E31, E37, F14"
---

**JEL Codes:** C32, C33, C53, E31, E37, F14

**Keywords:** inflation forecasting; graph neural networks; trade networks; ablation study; forecast evaluation; European Union

# 1. Introduction

A price increase in one country raises import costs in the countries that buy from it. A forecast that uses only a country's own data misses this link. Graph neural networks (GNNs) can represent it directly. Countries are nodes, trade flows are weighted edges, and each country's forecast can use the recent inflation of its trading partners.

A GNN that forecasts well is not evidence that the trade network matters. The same network also contains a nonlinear layer, a set of input features and, in some designs, a recurrent model of time. To separate these, a GNN must be compared with itself after the trade links are removed. We make that comparison by setting every link between countries to zero, which leaves the architecture unchanged and removes all cross-country information.

We ask three questions:

1.  Do GNNs forecast quarterly inflation in EU countries more accurately than a seasonal mean, ARIMA, exponential smoothing, vector autoregressions, a factor model, ridge regression and gradient boosting?
2.  Does a trade graph lower the error of a GNN relative to the same network without links?
3.  Do trade weights do better than equal weights?

The study covers all 27 EU member states and quarterly data from 2011Q1 to 2025Q4. The models use only past inflation, energy prices and simple functions of inflation and trade. The results may not carry over to monthly data, other countries or richer predictors.

The benchmark contains 15 models, eight graphs, three horizons and 20 seeds, which gives 39,390 combinations of model, graph, seed, horizon and forecast origin, and 1,063,530 country forecasts.

The seasonal mean has the lowest error at every horizon, and significantly beats one of the two GNNs at two horizons whenever that network uses links between countries. The only significant win for a GNN is against an LSTM (question 1). Every trade graph has a higher average error than the same network without trade links, but no difference is significant (question 2). Trade weights have a small, significant advantage over equal weights in one network at one horizon, and it does not survive a change in the training settings (question 3).

These results replace those in earlier drafts, which contained several errors. Section 4.6 and the Appendix describe them.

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

The panel covers all 27 EU member states: Austria (AUT), Belgium (BEL), Bulgaria (BGR), Croatia (HRV), Cyprus (CYP), Czechia (CZE), Denmark (DNK), Estonia (EST), Finland (FIN), France (FRA), Germany (DEU), Greece (GRC), Hungary (HUN), Ireland (IRL), Italy (ITA), Latvia (LVA), Lithuania (LTU), Luxembourg (LUX), Malta (MLT), the Netherlands (NLD), Poland (POL), Portugal (PRT), Romania (ROU), Slovakia (SVK), Slovenia (SVN), Spain (ESP) and Sweden (SWE). Trade with countries outside the EU is missing. The import shares below are therefore shares of imports from the other 26 countries, not of all imports.

The target is the year-over-year percentage change in the quarterly average of the harmonised index of consumer prices (HICP), from Eurostat. The models use the following inputs:

- **Inflation:** the country's own year-over-year HICP inflation.
- **Energy inflation:** the year-over-year change in the HICP for electricity, gas and other fuels (COICOP 04.5).
- **Inflation volatility:** the standard deviation of the country's inflation over the last four quarters.
- **Trade exposure:** total exports to, and total imports from, the other 26 countries, in euros.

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
| All 27 countries, pooled | 1620 | 2.66 | 3.38 | -2.32 | 25.88 |

<!-- end table 1 -->

*Notes: Eight of the 27 countries are shown. Source: Eurostat.*

All data are revised releases, so the exercise is not a real-time evaluation (Stark and Croushore, 2002). Trade among the first 20 countries in alphabetical order comes from the Comext release of July 2026, and trade with the other seven from the release of December 2026.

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

Nearly every pair of countries trades: 99.7% of the possible links are above zero. The graphs therefore differ in the weights on the links and hardly at all in which links exist, except for `top_k_incoming`. The weights also matter less than one might expect. Averaged over a country's partners, inflation weighted by import shares and inflation with equal weights have a correlation of 0.98. The remaining 0.3% of links (123 of 44,928 pairs and quarters, nearly all of them exports of Cyprus or Malta) have no complete trade figure, and we treat them as zero.

## 3.4 Files

| File | Rows | SHA-256 (first 16 characters) |
|:---|---:|:---|
| `forecasts.parquet` | 1,063,530 | `bd4f1883fbfaf3e7` |
| `calibration_forecasts.parquet` | 179,010 | `50b9ae4cf6869c4a` |
| `metrics.parquet` | 9,360 | `e34584f664ce973a` |
| `tests.parquet` | 510 | `3589ea439fd99ccd` |
| `graph_forecasts.parquet` (Table 9) | 981,720 | `6524c7fb0db37c29` |
| `simple_forecasts.parquet` (Table 10) | 106,353 | `5b0db0554e33c118` |

# 4. Methods

## 4.1 Evaluation design

The evaluation is pseudo-out-of-sample with an expanding window. At origin $t$ every model sees data up to quarter $t-1$, both as inputs and as training targets, and forecasts inflation in quarter $t+h$ for $h = 1, 2, 4$. The label $h = 1$ therefore refers to a target two quarters after the last observed inflation rate.

Every model is re-estimated at every origin. At the first test origin the learned models have 19 training quarters at $h = 1$, 18 at $h = 2$ and 16 at $h = 4$, each with 27 countries. By the last origin these grow to 53, 51 and 47.

No model was tuned. Each has a single configuration, fixed before the run (Table 3).

## 4.2 Models

**Table 3: Model configurations**

| Group | Model | Configuration |
|:---|:---|:---------------------------------------|
| Time series | Constant 2% | Forecasts 2% for every country and quarter |
| | Seasonal mean | Known price changes, then the country's average change for the season |
| | Persistence | Last observed inflation rate |
| | ARIMA | AR($p$) with a constant, $p \le 4$ chosen by AIC |
| | ETS | Additive errors, no trend, no seasonality |
| | VAR | Lag 1, 27 countries |
| | Shrinkage VAR | Lag 1, 27 countries, ridge penalty 1.0 |
| | Dynamic Factor | One factor with one lag, standardised series |
| Regression | Ridge | Penalty 1.0, standardised inputs |
| | Gradient Boosting | 100 iterations, learning rate 0.05, L2 penalty 1.0 |
| Neural, no graph | MLP | 1 hidden layer |
| | LSTM | 1 layer, four quarters of input |
| | TCN | 2 convolutions, four quarters of input |
| Graph | GCN | 1 graph convolution, one quarter of input |
| | Temporal Graph | 1 graph convolution and an LSTM, four quarters of input |

The five neural and graph models have hidden size 16. They are trained on all available data at once for 30 steps of the Adam optimiser at a learning rate of 0.01. They range from 97 parameters (GCN) to 2,273 (Temporal Graph), and each is trained with 20 random seeds (42 to 61). They all share these settings, so none is tuned to its best performance.

The shrinkage VAR pulls its slope coefficients towards zero, not towards a random walk, so it differs from a VAR with a Minnesota prior (Litterman, 1986). All linear models have an unpenalised constant. If a time-series model cannot be fitted, or its fit does not converge, the code uses the persistence forecast and records it. Neither happened in the reported run. The unrestricted VAR has 28 coefficients per country and no more than 28 quarters to fit them until 2018Q2, so its early forecasts come from a fit without residual degrees of freedom. We report it but do not test against it.

The seasonal mean works on the quarterly price index. A year-over-year rate adds up four quarterly changes. At $h = 1$ and $h = 2$ some of these are already known at the origin, and the model keeps them. Each unknown change is replaced by the country's average log change for the same quarter of the year over all earlier years.

## 4.3 Graph models

The GCN applies one graph convolution to the latest available inputs:

$$\mathbf{H} = \mathrm{ReLU}\!\left(\mathbf{X}\mathbf{W}_{\text{own}} + \mathbf{A}\mathbf{X}\mathbf{W}_{\text{others}}\right), \qquad \hat{\mathbf{y}} = \mathbf{H}\mathbf{v},$$

where $\mathbf{A}$ is the row-normalised graph, $\mathbf{X}$ holds inflation and energy inflation for the 27 countries, and $\mathbf{W}_{\text{own}}$, $\mathbf{W}_{\text{others}}$ and $\mathbf{v}$ are learned. Constants are omitted from the notation. This differs from the layer of Kipf and Welling (2017), which uses the same weights for a node and its neighbours. Separate weights ensure that no graph can remove a country's own history.

The Temporal Graph model applies the same convolution to each of the last four quarters, using the trade graph of that quarter, and passes the sequence for each country to an LSTM. A linear layer turns the final LSTM state into the forecast.

With `identity_no_trade`, $\mathbf{A} = \mathbf{0}$. The GCN then becomes a pooled neural network on each country's own inputs, and the Temporal Graph model becomes a pooled LSTM with an extra input layer. Everything else, including the random starting weights for a given seed, stays the same.

## 4.4 Prediction intervals

Intervals are normal and centred on the point forecast. Each combination of model, graph and horizon has one standard deviation, equal to its root mean squared error at the calibration origins. Only origins whose outcome falls before 2017Q1 are used, which leaves seven at $h = 1$, six at $h = 2$ and four at $h = 4$.

## 4.5 Statistical tests

The loss is the absolute error, averaged over countries and seeds at each origin. Each comparison is therefore one test on 32 to 35 loss differences. We use the test of Diebold and Mariano (1995) with the small-sample correction of Harvey et al. (1997). The variance uses Bartlett weights with $h$ lags, because the target is $h+1$ quarters after the last observed inflation rate. Confidence intervals are at the 95% level and use the standard error of the same test with a $t$ distribution.

With so few origins, these tests can reject too often. As a second check we recompute the p-values with fixed-smoothing critical values (Coroneo and Iacone, 2020), using Bartlett weights and a bandwidth of $\sqrt{n}$.

The network without links is nested in the network with links. In a finite sample the larger model pays for estimating weights that may be zero, so its forecasts can be worse even if the links carry information (Clark and West, 2007). Our tests compare forecast accuracy as it was achieved. They do not test whether the true weights on other countries are zero.

There are two families of tests:

- **Primary (78 tests):** each GNN on each graph against the same GNN on `identity_no_trade` and on `uniform`.
- **Secondary (432 tests):** each GNN on each graph against nine other models: the constant 2% forecast, the seasonal mean, ARIMA, ETS, Dynamic Factor, Ridge, Gradient Boosting, LSTM and TCN.

P-values are adjusted within each family with the method of Benjamini and Hochberg (1995) at a 5% rate. We call a result significant if its adjusted p-value is below 0.05.

## 4.6 Status of the design

The test period was already known, so this is not a test on unseen data. We had run the benchmark before with the first 20 EU members in alphabetical order, because the trade data had been collected only that far, and had seen those results. We then extended it to all 27 members. Before looking at any 27-country forecast error, we fixed the changes to the design and the rule for reading the results in a protocol, and committed the code. A trial with two seeds was checked only for missing forecasts and failed fits. The training settings of the networks stayed as they were in the 20-country run.

The protocol sets this rule. Trade links help if a trade graph has a significantly lower error than no links. Trade weights matter if a trade graph has a significantly lower error than equal weights. Either finding counts as robust only if it is also significant with fixed-smoothing critical values and `import_share` keeps the sign of the difference under three other training settings (Section 5.6). The constant 2% forecast and the seasonal mean were added to the benchmark after we had seen that they did well in earlier runs.

# 5. Results

## 5.1 GNNs against other models

**Table 4: MAE and RMSE by model (percentage points)**

<!-- table 4 -->

| Model | MAE h=1 | MAE h=2 | MAE h=4 | RMSE h=1 | RMSE h=2 | RMSE h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal mean | **1.379** | **1.957** | **2.600** | **2.407** | **3.428** | 4.493 |
| ARIMA | 1.629 | 2.414 | 3.636 | 2.576 | 3.910 | 6.014 |
| Persistence | 1.731 | 2.430 | 3.470 | 2.747 | 3.828 | 5.398 |
| ETS | 1.732 | 2.431 | 3.471 | 2.748 | 3.830 | 5.400 |
| Dynamic Factor | 1.863 | 2.443 | 3.353 | 2.880 | 3.825 | 5.205 |
| Shrinkage VAR | 1.903 | 3.070 | 5.415 | 2.845 | 4.858 | 10.284 |
| GCN (no trade) | 1.933 | 2.758 | 3.645 | 3.206 | 4.696 | 5.809 |
| MLP | 1.952 | 2.851 | 3.748 | 3.140 | 4.781 | 5.939 |
| Temporal Graph (no trade) | 2.054 | 2.405 | 2.863 | 3.572 | 4.079 | 4.697 |
| TCN | 2.143 | 3.080 | 3.590 | 3.655 | 5.237 | 5.472 |
| Ridge | 2.174 | 3.288 | 4.222 | 3.529 | 5.345 | 6.331 |
| Gradient Boosting | 2.244 | 3.302 | 4.003 | 3.625 | 5.028 | 5.640 |
| LSTM | 2.256 | 2.549 | 3.011 | 3.777 | 4.254 | 4.826 |
| Constant 2% | 2.484 | 2.536 | 2.647 | 4.256 | 4.315 | **4.442** |
| VAR | > 1,000 | > 1,000 | > 1,000 | > 1,000 | > 1,000 | > 1,000 |

<!-- end table 4 -->

*Notes: Neural and graph models are averaged over 20 seeds. GNNs use `identity_no_trade`. Lowest value in each column in bold. The VAR forecasts explode at one origin, 2018Q2, where the number of quarters equals the number of coefficients. From 2018Q3 on its MAE is 3.28, 5.57 and 13.05.*

The seasonal mean has the lowest MAE at every horizon: 1.379, 1.957 and 2.600. At $h = 1$, ARIMA is second (1.629) and the two GNNs are seventh and ninth. At $h = 2$ the Temporal Graph model (2.405) and ARIMA (2.414) are level in second place. At $h = 4$ the constant 2% forecast (2.647) and the Temporal Graph model (2.863) follow the seasonal mean.

The GNNs in Table 4 use no trade links. With a trade graph their errors are higher (Section 5.2).

Of the 432 secondary tests, 15 are significant. In 14 of them the seasonal mean beats the Temporal Graph model: at $h = 1$ and $h = 2$, with each of the seven graphs that link countries. The gaps are 0.69 to 0.72 points at $h = 1$ and 0.48 to 0.51 at $h = 2$. Without links the gaps are 0.67 and 0.45, with adjusted p-values of 0.06 and 0.05, both just above the threshold. The fifteenth is the only win for a GNN: the Temporal Graph model without links beats the LSTM at $h = 1$ by 0.20 points. The GCN does not differ significantly from any of the nine models, and neither GNN differs significantly from ARIMA, the dynamic factor model or the constant forecast.

Figure 1 shows the errors and their range over seeds. The GCN and the MLP depend strongly on the seed: the GCN's MAE at $h = 1$ runs from 1.62 to 2.25.

![Mean absolute error by model and horizon. GNNs use `identity_no_trade`. Lines show the range over 20 seeds. The VAR is left out (see Table 4).](paper/figures/model_errors.png){#fig:model_errors width=95%}

## 5.2 Trade graphs against no trade links

**Table 5: MAE by graph (percentage points)**

<!-- table 5 -->

| Graph | GCN h=1 | GCN h=2 | GCN h=4 | Temporal h=1 | Temporal h=2 | Temporal h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `identity_no_trade` | **1.933** | **2.758** | **3.645** | **2.054** | **2.405** | **2.863** |
| `import_share` | 2.361 | 3.403 | 4.199 | 2.071 | 2.442 | 2.963 |
| `export_share` | 2.347 | 3.381 | 4.175 | 2.072 | 2.441 | 2.967 |
| `undirected` | 2.355 | 3.391 | 4.183 | 2.071 | 2.442 | 2.964 |
| `log_trade` | 2.352 | 3.382 | 4.156 | 2.088 | 2.464 | 2.998 |
| `top_k_incoming` | 2.382 | 3.420 | 4.187 | 2.073 | 2.441 | 2.950 |
| `degree_preserving_random` | 2.344 | 3.360 | 4.101 | 2.094 | 2.468 | 2.988 |
| `uniform` | 2.349 | 3.375 | 4.139 | 2.090 | 2.467 | 3.000 |

<!-- end table 5 -->

*Notes: Averages over 20 seeds. Temporal is the Temporal Graph model. Lowest value in each column in bold.*

The graph without links between countries has the lowest MAE in every column of Table 5. Table 6 gives the differences and tests. All 42 differences are positive, so the average error is higher with every graph than without links, but none is significant.

**Table 6: Difference in MAE from `identity_no_trade`, with adjusted p-value**

<!-- table 6 -->

| Graph | GCN h=1 | GCN h=2 | GCN h=4 | Temporal h=1 | Temporal h=2 | Temporal h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `import_share` | +0.428 (0.39) | +0.646 (0.39) | +0.554 (0.39) | +0.016 (0.53) | +0.037 (0.39) | +0.100 (0.39) |
| `export_share` | +0.414 (0.39) | +0.623 (0.39) | +0.530 (0.39) | +0.018 (0.47) | +0.036 (0.39) | +0.104 (0.39) |
| `undirected` | +0.422 (0.39) | +0.633 (0.39) | +0.537 (0.39) | +0.016 (0.53) | +0.037 (0.39) | +0.101 (0.39) |
| `log_trade` | +0.419 (0.39) | +0.624 (0.39) | +0.510 (0.39) | +0.033 (0.39) | +0.059 (0.32) | +0.136 (0.30) |
| `top_k_incoming` | +0.449 (0.39) | +0.663 (0.39) | +0.542 (0.40) | +0.018 (0.46) | +0.036 (0.39) | +0.087 (0.39) |
| `degree_preserving_random` | +0.411 (0.39) | +0.602 (0.39) | +0.456 (0.39) | +0.040 (0.30) | +0.063 (0.26) | +0.125 (0.30) |
| `uniform` | +0.416 (0.39) | +0.617 (0.39) | +0.494 (0.39) | +0.036 (0.39) | +0.062 (0.30) | +0.137 (0.30) |

<!-- end table 6 -->

*Notes: Percentage points; positive values mean a higher error than without links. Adjusted p-values in brackets.*

For the GCN, the MAE is 0.41 to 0.66 points higher with the five trade graphs, or 14% to 24%. The confidence intervals are wide: for `import_share` at $h = 1$ the interval runs from $-0.26$ to 1.11. For the Temporal Graph model it is 0.02 to 0.14 points higher, or 1% to 5%.

The two networks differ in how much these tests can show. For `import_share`, the smallest difference that a 5% test would detect with 80% probability, before any adjustment for multiple tests, is 0.97, 1.66 and 1.43 points for the GCN at $h = 1, 2, 4$. That is 39% to 60% of its MAE, so the GCN tests say little about gains of a realistic size. For the Temporal Graph model it is 0.06, 0.08 and 0.19 points, or 3% to 7%. Across the five trade graphs, the intervals for this model rule out gains of more than 0.024, 0.022 and 0.064 points (Figure 2). For the GCN they include gains of up to 0.53 points.

The result does not depend on which countries are counted. With `import_share`, the average error is higher than without links both for the 20 countries in our earlier run and for the seven added since, in both networks and at all three horizons.

![Difference in MAE between each graph and `identity_no_trade`, with 95% confidence intervals. The two rows use different scales.](paper/figures/graph_differences.png){#fig:graph_differences width=95%}

## 5.3 Trade weights against equal weights

**Table 7: Difference in MAE from `uniform`, with adjusted p-value**

<!-- table 7 -->

| Graph | GCN h=1 | GCN h=2 | GCN h=4 | Temporal h=1 | Temporal h=2 | Temporal h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `import_share` | +0.012 (0.79) | +0.028 (0.71) | +0.060 (0.61) | -0.019 (0.22) | **-0.024 (0.01)** | -0.037 (0.39) |
| `export_share` | -0.001 (0.94) | +0.006 (0.84) | +0.036 (0.66) | -0.018 (0.08) | **-0.025 (0.00)** | -0.033 (0.39) |
| `undirected` | +0.007 (0.85) | +0.016 (0.78) | +0.043 (0.66) | -0.019 (0.14) | **-0.025 (0.00)** | -0.036 (0.39) |
| `log_trade` | +0.003 (0.58) | +0.007 (0.55) | +0.016 (0.47) | -0.002 (0.08) | -0.003 (0.08) | -0.002 (0.55) |
| `top_k_incoming` | +0.033 (0.58) | +0.045 (0.65) | +0.048 (0.68) | -0.018 (0.39) | -0.026 (0.18) | -0.050 (0.39) |
| `degree_preserving_random` | -0.005 (0.85) | -0.015 (0.66) | -0.038 (0.39) | +0.004 (0.39) | +0.001 (0.87) | -0.012 (0.39) |

<!-- end table 7 -->

*Notes: Percentage points; negative values mean a lower error than with equal weights. Adjusted p-values in brackets; bold if below 0.05.*

For the GCN, no graph differs significantly from equal weights. For the Temporal Graph model, all five trade graphs have a lower MAE than equal weights at every horizon, and three of the differences at $h = 2$ are significant: `import_share`, `export_share` and `undirected`. They stay significant with fixed-smoothing critical values, where the adjusted p-values are 0.014 to 0.016. The differences are small, 0.024 to 0.025 points or 1% of the MAE. The three tests share a comparator and use similar graphs, so they are close to one result and should not be counted as three.

By the rule in Section 4.6 this advantage is not robust. With `import_share` at $h = 2$, the difference from equal weights is positive in all three other training settings: 0.01, 0.08 and 0.63 points (Section 5.6). It also does not make trade links useful for forecasting here, because the same three graphs still have a higher MAE than the network without links.

## 5.4 The inflation surge

The following analysis was not part of the protocol. We split the origins by the last average inflation rate known to the models. It was above 5% at eight origins, 2022Q1 to 2023Q4.

At those origins the GCN's MAE is higher with `import_share` than without links by 1.79, 2.66 and 2.09 points at $h = 1, 2, 4$. At all other origins the difference is 0.02 to 0.04. Figure 3 shows that at $h = 1$ nearly all of the difference comes from three origins near the peak, 2022Q3 to 2023Q1. At this horizon the GCN forecast too much inflation at the eight origins, by 4.5 points on average with `import_share` and by 1.0 points without links. The `uniform` and `degree_preserving_random` graphs show the same pattern, so it does not come from the trade weights.

For the Temporal Graph model, `import_share` makes little difference in either period at $h = 1$ and $h = 2$: between $-0.02$ and 0.05 points. At $h = 4$ the MAE is higher by 0.25 points at the eight origins and by 0.05 at the others.

![Top: average inflation in the last quarter known at each origin. Bottom: MAE with `import_share` minus MAE with `identity_no_trade` at $h = 1$.](paper/figures/gap_over_time.png){#fig:gap width=75%}

## 5.5 Prediction intervals

**Table 8: CRPS and coverage of 80% intervals**

<!-- table 8 -->

| Model | CRPS h=1 | CRPS h=2 | CRPS h=4 | Cov-80 h=1 | Cov-80 h=2 | Cov-80 h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal mean | **1.133** | **1.628** | 2.179 | 0.725 | 0.730 | 0.716 |
| ARIMA | 1.359 | 2.067 | 3.167 | 0.564 | 0.516 | 0.510 |
| Persistence | 1.479 | 2.133 | 3.114 | 0.505 | 0.434 | 0.409 |
| ETS | 1.480 | 2.134 | 3.114 | 0.507 | 0.436 | 0.407 |
| Dynamic Factor | 1.567 | 2.115 | 2.992 | 0.507 | 0.472 | 0.434 |
| Shrinkage VAR | 1.554 | 2.641 | 4.915 | 0.492 | 0.398 | 0.359 |
| GCN (no trade) | 1.654 | 2.446 | 3.261 | 0.442 | 0.390 | 0.350 |
| MLP | 1.667 | 2.527 | 3.358 | 0.448 | 0.392 | 0.351 |
| Temporal Graph (no trade) | 1.779 | 2.101 | 2.508 | 0.485 | 0.435 | 0.413 |
| TCN | 1.878 | 2.757 | 3.187 | 0.474 | 0.411 | 0.345 |
| Ridge | 1.914 | 2.991 | 3.847 | 0.451 | 0.375 | 0.299 |
| Gradient Boosting | 1.971 | 2.972 | 3.582 | 0.443 | 0.369 | 0.291 |
| LSTM | 1.949 | 2.224 | 2.639 | 0.436 | 0.423 | 0.400 |
| Constant 2% | 2.030 | 2.071 | **2.161** | 0.753 | 0.746 | 0.726 |
| VAR | > 1,000 | > 1,000 | > 1,000 | 0.467 | 0.418 | 0.203 |

<!-- end table 8 -->

*Notes: CRPS is the continuous ranked probability score; lower is better. Cov-80 is the share of outcomes inside the 80% interval. Neural and graph models are averaged over 20 seeds, and GNNs use `identity_no_trade`.*

The seasonal mean has the lowest CRPS at $h = 1$ and $h = 2$, and is close behind the constant forecast at $h = 4$. The 80% intervals contain far fewer than 80% of outcomes: 29% to 75% for all models except the VAR, which falls to 20% at $h = 4$. The widths were set on 2015 and 2016 origins, when inflation was low and stable, so they are too narrow for the errors of 2022. The constant forecast and the seasonal mean come closest, at 72% to 75%. Figure 4 shows both interval levels.

![Coverage of the 80% and 95% prediction intervals by model, averaged over horizons. Dashed lines mark the nominal rates.](paper/figures/interval_coverage.png){#fig:coverage width=90%}

## 5.6 Further checks

These checks were listed in the protocol before we saw the 27-country results. They use the same test period, so they are not new evidence.

**Training settings.** We retrained both networks with 20 seeds under three other settings: with the target standardised, with 100 optimiser steps, and with both. Table 9 compares `import_share` with no links.

**Table 9: MAE without links, and difference with `import_share`, by training setting (p-value)**

<!-- table 9 -->

| Network and training | No links h=1 | No links h=2 | No links h=4 | Links h=1 | Links h=2 | Links h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| GCN, benchmark | 1.933 | 2.758 | 3.645 | +0.428 (0.21) | +0.646 (0.27) | +0.554 (0.27) |
| GCN, scaled target | 2.140 | 3.213 | 3.947 | +0.018 (0.88) | +0.339 (0.37) | +0.698 (0.22) |
| GCN, 100 steps | 2.205 | 3.348 | 4.051 | +0.187 (0.31) | +0.629 (0.24) | +0.976 (0.22) |
| GCN, both | 2.407 | 3.819 | 4.609 | +0.204 (0.24) | +0.887 (0.26) | +2.287 (0.20) |
| Temporal, benchmark | 2.054 | 2.405 | 2.863 | +0.016 (0.41) | +0.037 (0.21) | +0.100 (0.15) |
| Temporal, scaled target | 2.084 | 3.000 | 3.621 | +0.042 (0.55) | +0.072 (0.38) | +0.771 (0.16) |
| Temporal, 100 steps | 1.882 | 2.743 | 3.207 | +0.076 (0.50) | +0.160 (0.24) | +0.640 (0.23) |
| Temporal, both | 1.955 | 3.265 | 3.974 | +0.433 (0.11) | +1.050 (0.05) | +1.701 (0.19) |

<!-- end table 9 -->

*Notes: Percentage points; positive differences mean a higher error with links. P-values are not adjusted. Temporal is the Temporal Graph model; "both" means a scaled target and 100 steps.*

The MAE is higher with links in all 18 new comparisons. None of the differences is significant; the smallest unadjusted p-value is 0.051. Their size depends heavily on the training: for the GCN at $h = 1$ the gap is 0.02 to 0.20 points, against 0.43 in the benchmark, and for the Temporal Graph model at $h = 4$ it is 0.64 to 1.70, against 0.10. We therefore put no weight on any particular size.

Against equal weights, `import_share` has a higher MAE in 16 of the 18 comparisons. In the other two, both for the Temporal Graph model at $h = 1$, it is lower by less than 0.01 points.

The other settings do not make the networks better forecasters overall. With 100 steps the MAE of the Temporal Graph model without links falls from 2.05 to 1.88 at $h = 1$, or to 1.96 if the target is also standardised. In the other 16 cases the MAE without links is higher than in the benchmark.

**Linear models.** We also added trade links to linear regressions on a country's own past inflation. Table 10 covers twelve versions, with one or two lags, with or without energy inflation, and with coefficients that are pooled, pooled with country intercepts, or separate for each country. The links add the import-share average of the same variables in the other countries.

**Table 10: MAE of linear models without links, and difference with `import_share` (p-value)**

<!-- table 10 -->

| Linear model | No links h=1 | No links h=2 | No links h=4 | Links h=1 | Links h=2 | Links h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pooled, 1 lag | 1.969 | 2.815 | 3.317 | +0.120 (0.32) | +0.265 (0.27) | +0.361 (0.20) |
| Pooled, 1 lag, energy | 1.995 | 2.886 | 3.470 | +0.081 (0.56) | +0.345 (0.18) | +1.183 (0.15) |
| Pooled, 2 lags | 1.633 | 2.435 | 3.211 | +0.094 (0.40) | +0.283 (0.22) | +0.544 (0.24) |
| Pooled, 2 lags, energy | 1.609 | 2.370 | 3.289 | -0.103 (0.46) | -0.088 (0.70) | +1.020 (0.26) |
| Country intercepts, 1 lag | 1.989 | 2.837 | 3.297 | +0.093 (0.42) | +0.218 (0.35) | +0.343 (0.26) |
| Country intercepts, 1 lag, energy | 2.004 | 2.886 | 3.421 | +0.056 (0.69) | +0.314 (0.19) | +1.142 (0.15) |
| Country intercepts, 2 lags | 1.628 | 2.422 | 3.281 | +0.075 (0.52) | +0.263 (0.26) | +0.456 (0.28) |
| Country intercepts, 2 lags, energy | 1.608 | 2.373 | 3.325 | -0.105 (0.46) | -0.092 (0.70) | +1.045 (0.24) |
| By country, 1 lag | 2.061 | 2.945 | 3.646 | +0.080 (0.43) | +0.257 (0.21) | +0.370 (0.19) |
| By country, 1 lag, energy | 2.126 | 3.163 | 4.128 | +0.073 (0.49) | +0.275 (0.09) | +1.097 (0.09) |
| By country, 2 lags | 1.738 | 2.617 | 3.890 | +0.055 (0.52) | +0.209 (0.16) | +0.152 (0.37) |
| By country, 2 lags, energy | 1.907 | 2.909 | 4.562 | +0.043 (0.82) | +0.239 (0.46) | +1.204 (0.23) |

<!-- end table 10 -->

*Notes: Percentage points; positive differences mean a higher error with links. P-values are not adjusted.*

Trade links lower the MAE in 4 of 36 cases, by at most 0.105 points. In the other 32 the MAE is higher with links. The smallest p-value is 0.09. With equal weights in place of import shares, the MAE is higher than without links in all 36 cases. Part of this may be the cost of estimating extra coefficients on a short sample and not a lack of information in the links (Section 4.5).

**Seasonal mean.** Two other versions use only the last five years, or rescale the seasonal pattern so that prices grow by 2% a year. Both still have the lowest MAE of all models at $h = 1$ (1.490 and 1.415) and $h = 2$ (2.145 and 2.009). At $h = 4$ the first (2.863) is behind the constant 2% forecast. The second (2.647) is almost identical to that forecast, because none of the four quarterly changes is known yet. The lead of the main version over ARIMA is not significant at any horizon; the smallest unadjusted p-value is 0.21.

# 6. Discussion

## 6.1 What the comparison shows

We find no evidence that trade links improve inflation forecasts from these networks. The network without links has the lower average error in every comparison, under every training setting we tried. In the benchmark, adding links changes the GCN's error far more than the choice between trade weights, shuffled weights and equal weights.

The two networks behave differently in the benchmark. The GCN's average error rises when it receives information about other countries, whatever the weights, and mostly when inflation is far above anything in its training data. Before 2021Q4, average inflation in the panel had never exceeded 3.4%. Forecasts at the peak therefore extrapolate, and the neighbour term gives the GCN a second input that rises with the common surge. The Temporal Graph model shows little of this in the benchmark, but its gap also becomes large at $h = 4$ under the other training settings. The contrast between the networks may therefore come from the training and not from the architecture. We have not tested these explanations.

There are at least three possible reasons why the links do not help, and this design cannot separate them. Own inflation and energy prices may already contain the information in partners' inflation. This would fit the finding of Ciccarelli and Mojon (2010) that much of inflation is common across countries. Spillovers that take place within a few months may be lost in quarterly averages. Trade values may be poor measures of price pass-through, which also depends on invoicing currency, market structure and the scope for substitution.

The small differences between weighting schemes agree with earlier work on linear models. Dewachter et al. (2012) obtain similar results with weights based on borders, distance and trade, and Kabukçuoğlu and Martínez-García (2018) find that no scheme does consistently better than equal weights.

## 6.2 Horizon

The models with the lowest errors at $h = 4$ are those that return to an average: the seasonal mean, the constant forecast and the two networks with an LSTM. Their advantage comes mostly from the fall in inflation after 2022. At the four origins in 2023 their MAE is between 1.0 and 1.7, and that of every other model is above 5.3. The test period contains only one such episode, so the ranking at $h = 4$ may not hold elsewhere.

The seasonal mean also leads at the shorter horizons. Part of the year-over-year rate one or two quarters ahead is already fixed by past price changes. The seasonal mean uses those changes directly, while the other models see inflation only as year-over-year rates.

## 6.3 Limitations

1.  The corrected design was fixed after we had seen earlier results for the same period (Section 4.6). The results are not a test on unseen data.
2.  A single episode of high inflation has a large effect on average errors, and there are only 32 to 35 origins. The GCN tests could miss gains of more than a third of the MAE (Section 5.2).
3.  All neural and graph models share one configuration and none is tuned. The size of the gap between networks with and without links depends on the training settings (Section 5.6). Tuning each model could change the ranking.
4.  The first forecasts rest on 16 to 19 quarters of data, few for a model with up to 2,273 parameters.
5.  We estimate no global VAR and no VAR with a Minnesota prior. The unrestricted VAR has too many coefficients for this sample and its errors are not informative.
6.  The widths of the prediction intervals rest on four to seven origins with low inflation, and coverage is far below the nominal rate. The CRPS results are secondary.
7.  The data are revised releases, so the study does not reproduce what a forecaster knew at the time.
8.  The import shares leave out all countries outside the EU (Section 3.1), and the trade data combine two Eurostat releases.
9.  The results apply to quarterly data, a small set of inputs and two network designs. They are about forecast accuracy and do not identify causes of inflation.

## 6.4 Next steps

The main limitation is that every result here comes from a period we already knew. Eurostat publishes HICP and bilateral trade for years before 2010, which played no part in this work. A single hypothesis about import partners could be tested once on that period, with the test published in advance. Monthly data suit this better than quarterly data, because spillovers that last a few months are easier to see at that frequency.

# 7. Conclusion

Adding trade links to two graph neural networks did not improve their forecasts of inflation in the 27 EU countries. In both networks and at all three horizons, the version without links had the lowest average error. The differences are not statistically significant, so we cannot say that the links are harmful. For the Temporal Graph model the confidence intervals rule out gains of more than 0.07 percentage points in MAE. For the GCN they do not rule out gains of up to 0.53 points. Trade weights did slightly better than equal weights in one network at one horizon, but not when that network was trained differently.

A seasonal mean had the lowest error at every horizon. Neither network was significantly more accurate than ARIMA, a dynamic factor model or a constant forecast of 2%.

An earlier run of this benchmark was misleading because a coding error removed each country's own history from most trade graphs. Studies that use GNNs on economic networks should compare each network with the same network without links and with equal weights, and check that every graph keeps each node's own inputs.

# Data and code availability

HICP and energy prices come from the Eurostat HICP database, and bilateral trade from Eurostat Comext. The code, configuration, raw and processed data are at <https://github.com/mrayanasim09/MarketEquationDiscovery>. The script `reproduce.sh` runs the benchmark reported here, which was produced by commit `e2d697c`. The result files are attached to the repository's v2.3.0 release, and Section 3.4 lists their hashes. A new run gives new hashes, because each file stores the time of the run.

An earlier and different version of this project is on SSRN: <https://doi.org/10.2139/ssrn.7009041>. It covered 23 economies with different data. Its abstract states that network spillovers dominate the forecasts for open emerging economies and advises central banks to track the structure of trade networks. The EU results in this paper give no support for that advice.

# Declarations

**Conflict of interest:** none. **Funding:** none.

**Use of generative AI:** Claude (Anthropic) was used in 2026 to write and revise the code, run the analysis, search the literature, and draft and edit the text. The author directed this work and is responsible for the content of the paper.

# Appendix: Corrections to earlier drafts

All results in this paper come from a new run (v2.3). Earlier drafts reported two other runs.

The first (v2.1) had the following errors:


- In six of seven trade graphs, a country's own inputs had almost no weight, because a self-loop of 1 was added to trade values in euros. Own and partner inputs now have separate parameters.
- Most graphs weighted export destinations although the argument is about import costs. All trade graphs except `export_share` and `undirected` now use imports.
- The learned models trained on one more quarter of inflation than the time-series models, and the GCN on three more origins than the other learned models. All models now have the same cutoff, and all learned models the same origins.
- The ridge model, the VAR with shrinkage and the dynamic factor model had no constant. The dynamic factor model failed at some origins and was replaced by persistence without a record.
- The interval widths were partly set with outcomes from 2017, inside the test period, and were the same at every horizon.
- Trade graphs were not tested against the control graph, and each of 20 seeds was tested separately. One draft reported seeds with significant wins over ARIMA; there were none.
- Drafts described a Minnesota prior, an attention mechanism and tuning that the code did not contain.
- Four references that could not be verified were removed, and the authors of Kawamoto et al. (2018) were corrected.

The second (v2.2) corrected these errors but had three problems of its own:

- It covered only the first 20 EU members in alphabetical order. Import shares left out the other seven members, which supply about a fifth of the 20 countries' imports from the EU.
- The dynamic factor model stopped after 50 fitting steps, before it had converged. In that draft it had the lowest MAE at $h = 4$. Fully fitted on the same 20 countries, it does not.
- Trade weights beat equal weights significantly in four comparisons. The result was not robust to other training settings, which that draft did not report.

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
