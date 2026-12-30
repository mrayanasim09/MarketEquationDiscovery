---
title: "Do Trade Networks Help Graph Neural Networks Forecast Inflation? Evidence from a Short Panel of 27 European Union Countries"
author:
  - name: Rayyan Asim
    affiliation: Independent Researcher
    email: mrayanasim09@gmail.com
    orcid: 0009-0005-7280-730X
date: "2026-12-30"
abstract: |
  Graph neural networks can use trade links between countries to forecast inflation. We test whether such links help in the 27 European Union countries, with quarterly data and forecast origins from 2017Q1 to 2025Q3. The targets lie two, three and five quarters after the last observed inflation rate. Fifteen model versions (13 variants of three small networks, a global VAR and a network autoregression) are each run with import shares, with equal weights and without links. Adding import shares never lowers the mean absolute error significantly, and in 41 of 45 comparisons the error is higher than without links. The part common to all countries is higher with links in all 45 comparisons. The country-specific part is lower in 35, but equal weights do at least as well in 41, so this gain does not depend on who trades with whom. Simulated panels show that the comparison with no links could not have found a spillover one quarter ahead: with the actual surge of 2021 to 2023 in the sample, links never lower the error significantly, even when a strong spillover is built in. In-sample regressions have more power. Their estimates of the spillover are positive but imprecise, and the regressions were chosen or added after seeing these data. A seasonal autoregression for each country, without links, has a lower error than every network at every horizon, though not significantly.
keywords:
  - inflation forecasting
  - graph neural networks
  - trade networks
  - global VAR
  - forecast evaluation
  - European Union
jel: "C32, C33, C53, E31, E37, F14"
---

**JEL Codes:** C32, C33, C53, E31, E37, F14

**Keywords:** inflation forecasting; graph neural networks; trade networks; global VAR; forecast evaluation; European Union

# 1. Introduction

A price increase in one country raises import costs in the countries that buy from it. Graph neural networks can represent this directly: countries are nodes, trade flows are weighted edges, and each forecast can use the recent inflation of a country's trading partners. We ask whether this helps to forecast inflation in the 27 countries of the European Union.

An accurate graph network is not evidence that the trade network matters. The network also contains a nonlinear layer, a set of inputs and often a model of time. Even a gain from links need not come from trade, because partners' inflation is a good measure of inflation everywhere. We therefore compare each model with two versions of itself. In one, all links are removed. In the other, every country puts the same weight on every other country, which keeps foreign inflation and drops the trade pattern.

Fifteen model versions go through this comparison: two graph networks under four training settings, tuned versions of both, three networks that start from a seasonal forecast, a global VAR and a network autoregression. Many of them are variants of the same two networks. All forecasts are pseudo-out-of-sample, at origins from 2017Q1 to 2025Q3.

There are four findings. First, adding import shares to a model never lowers its mean absolute error (MAE) significantly. The error is higher than without links in 41 of 45 comparisons of model version and horizon, and in 32 of 36 for twelve linear regressions. Second, the error has two parts that behave differently. With links, the part common to all countries is higher in all 45 comparisons, and in 31 of them more than half of the increase comes from the eight origins in 2022 and 2023. With links, the country-specific part is lower in 35 of 45, by about 3% in the simplest network and by over 20% in the global VAR. Third, this second effect needs neither trade data nor a network. Equal weights do at least as well on the country-specific part in 41 of 45 comparisons. None of the differences in the two parts is significant, so they describe this sample and may not hold in another. A simple autoregression that separates a country's deviation from the EU average gives most of the same gain. On the total error, import shares are significantly better than equal weights in one of 45 comparisons, by 1%.

Fourth, a comparison of forecasts with and without links could not have found a spillover in this sample. In simulated panels that follow the actual path of common inflation, no model has a significantly lower error with links, even with a strong spillover. A surge without any spillover also raises the error of the simplest network by about as much as in the actual data. We therefore read the first finding as an absence of evidence. In-sample regressions that use only differences between countries have more power. On quarterly data they give a spillover of 0.30 with a 95% interval from 0.02 to 0.58, which is not significant in a placebo test. A regression on monthly data gives 0.23 and passes the same test, but it was chosen after many tries on these data. The estimates suggest a spillover along trade links and do not establish one.

A seasonal autoregression for each country, with four seasonal means, one autoregressive coefficient and no links, has a lower error than every network at every horizon. The difference is not significant after adjustment for the number of tests.

The contribution is a way of testing graph networks on economic panels: a control without links, a control with equal weights, a split of the error into common and country-specific parts, and simulated panels that show which spillovers each test could have found. With only the first control, our simplest network would suggest that foreign inflation is useless. With only the country-specific part, the global VAR would suggest that trade links help.

The results are for small networks, quarterly data and at most 53 training quarters. They do not show that trade is irrelevant for inflation.

# 2. Related literature

## 2.1 Forecasting inflation

Simple forecasts of inflation are hard to beat. Atkeson and Ohanian (2001) find that Phillips-curve forecasts of US inflation do no better than a naive one, and Stock and Watson (2007) show that US inflation became harder to forecast relative to simple univariate models. Faust and Wright (2013) review the wider evidence. Machine learning methods, random forests in particular, can improve US forecasts when many predictors are available (Medeiros et al., 2021), and much of the gain comes from nonlinearity (Goulet Coulombe et al., 2022).

Evidence on neural networks is mixed (Makridakis et al., 2018; Hewamalage et al., 2021). Medeiros et al. (2026) find that random forests and neural networks are very competitive in a large panel of countries. Angelopoulos et al. (2026) is the study closest to ours: quarterly data for 20 euro-area countries, and a pooled neural network that beats ARIMA and a naive forecast in almost all countries and horizons. Section 6.2 compares their results with ours.

## 2.2 Inflation across countries

Much of inflation is shared. Ciccarelli and Mojon (2010) find that a common factor accounts for nearly 70% of the variance of inflation in 22 OECD countries. Auer et al. (2019) attribute half of the global component of producer prices to international input linkages.

Several studies report that foreign information improves forecasts. Pesaran et al. (2009) average forecasts over many versions of a global VAR and beat univariate benchmarks, for inflation among other variables. In industrial economies this holds one quarter ahead, while four quarters ahead a random walk does better. Crespo Cuaresma et al. (2016) add Bayesian shrinkage to a global VAR and improve on both an autoregression and separate country VARs for most variables. Dées and Güntner (2017) forecast inflation by sector in the euro area and its four largest members with a panel VAR, which does well at short horizons and less well at longer ones. Cepni and Clements (2024) find that global inflation factors improve inflation forecasts for emerging European countries.

These studies show that foreign inflation can help, but not that *trade* weights are needed to use it. Where weights have been compared, trade has no clear advantage. Martin and Crespo Cuaresma (2017) find that global VARs with trade weights forecast worse than versions with financial or distance weights. Kabukçuoğlu and Martínez-García (2018) find that foreign inflation helps in 14 advanced economies and that no weighting scheme does consistently better than equal weights. Dewachter et al. (2012) obtain similar spillovers in Europe with weights based on borders, distance and trade.

## 2.3 Graph networks and their controls

A graph network averages the features of a node's neighbours and passes the result through learned layers (Kipf and Welling, 2017). Later designs add a model of time (Li et al., 2018; Wu et al., 2021) or learn the weights on neighbours by attention (Veličković et al., 2018). Network autoregressions are the linear counterpart (Knight et al., 2020). Nason and Wei (2022) apply them to purchasing managers' indices with networks built from export data. Nason and Palasciano (2026) forecast UK consumer prices with *randomly generated* networks and report gains over standard benchmarks, so a useful forecast from a network model is not evidence for the particular network.

Two studies in other fields remove or replace the edges. Kirschstein and Sun (2024) find that a flood-forecasting network does not benefit from the river network. Campagne et al. (2026) find that edges do not account for most of the gain of electricity-load networks. We bring this check to macroeconomic forecasting and add a split of the error into a common and a country-specific part, tests for nested models, and simulated panels that show how large a spillover each model would find.

# 3. Data

## 3.1 Countries, variables and sample

The panel covers the 27 EU member states. The target is the year-over-year percentage change in the quarterly average of the harmonised index of consumer prices (HICP), from Eurostat. The networks see two inputs per country: its inflation and its energy inflation (HICP for electricity, gas and other fuels, COICOP 04.5). Table 1 summarises the target.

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

Price indices start in 2010Q1 and year-over-year rates in 2011Q1. Forecasts are evaluated at origins from 2017Q1 to 2025Q3: 35 origins at $h = 1$, 34 at $h = 2$ and 32 at $h = 4$. Eurostat has earlier data, and a longer sample would help. We have not used or looked at the values from before 2010, because they are the only data left for a test that is not influenced by the results in this paper (Section 6.4). All series are revised releases, so this is not a real-time exercise (Stark and Croushore, 2002).

## 3.2 Graphs

Monthly bilateral exports from Eurostat Comext are summed to quarters. The main graph is `import_share`: the weight that country $i$ places on country $j$ is $j$'s share of $i$'s imports from the EU. If $i$ buys from $j$, higher prices in $j$ raise costs in $i$, and the effect should grow with that share. Two controls run alongside it. With **equal weights** each country places the same weight on every other country, which keeps foreign information and ignores trade. With **no links** all weights are zero. The architecture is the same, but each country sees only its own data. Appendix A reports four other trade graphs and a graph with trade values shuffled among pairs of countries, again in every quarter.

Rows sum to 1 and the diagonal is zero, because a country's own inputs have separate parameters. The weights come from the quarter in which the inputs were observed, and in the global VAR from the last four quarters.

Trade shares leave out the United Kingdom and all other countries outside the EU. Of the possible links, 99.7% are above zero, so the graphs differ in their weights and hardly at all in which links exist. Trade among the first 20 countries in alphabetical order comes from the Comext release of July 2026, and trade with the other seven from the release of December 2026.

## 3.3 What a trade graph can add

Import-weighted partner inflation is $\sum_j w_{ij}\pi_j$. Over all countries and quarters it has a correlation of 0.98 with the equal-weighted average of the other countries. That number mostly reflects time: when inflation rises everywhere, both averages rise. Within a quarter the correlation is $-0.55$. The equal-weighted average of the others is then highest where a country's own inflation is lowest, so the figure says that countries with high inflation tend to import from others with high inflation.

This country-specific signal is small. Within a quarter, import-weighted partner inflation has a standard deviation of 0.45 points, against 1.71 for inflation itself. The first principal component explains 89% of the variance of the standardised panel. A network that receives partner inflation therefore receives mostly a measure of common inflation, plus a small signal about who trades with whom. Section 5.3 separates the two.

# 4. Methods

## 4.1 Evaluation design

The evaluation uses an expanding window. At origin $t$ every model sees data up to quarter $t-1$, for inputs and for training targets, and forecasts inflation in quarter $t+h$ for $h = 1, 2, 4$. The target is therefore two, three or five quarters after the last observed inflation rate. Every model is estimated again at every origin. At the first origin the networks have 19, 18 and 16 training quarters at $h = 1, 2, 4$, each with 27 countries. By the last origin these grow to 53, 51 and 47.

## 4.2 Models with and without links

Each model in this group runs three times: with import shares, with equal weights and without links.

**Benchmark networks.** The GCN applies one graph convolution to the latest inputs:

$$\mathbf{H} = \mathrm{ReLU}\!\left(\mathbf{X}\mathbf{W}_{\text{own}} + \mathbf{A}\mathbf{X}\mathbf{W}_{\text{others}}\right), \qquad \hat{\mathbf{y}} = \mathbf{H}\mathbf{v}.$$

$\mathbf{A}$ is the graph and $\mathbf{X}$ holds the inputs of the 27 countries. $\mathbf{W}_{\text{own}}$, $\mathbf{W}_{\text{others}}$ and $\mathbf{v}$ are learned. Constants are omitted. The layer differs from that of Kipf and Welling (2017), which shares weights between a node and its neighbours; separate weights ensure that no graph can remove a country's own history. We keep the name GCN for brevity. The Temporal Graph model applies the same convolution to each of the last four quarters and passes the sequence to an LSTM. Both have hidden size 16 and are trained for 30 steps of the Adam optimiser at a learning rate of 0.01, with 20 random seeds.

**Other training settings.** Both networks are also trained with a standardised target, with 100 steps, and with both changes. A tuned version of each chooses, at every origin, among 16 combinations of steps, hidden size and target scale by the error on the last four training origins.

**Anchored networks.** When $h$ is 1 or 2, two or one of the four quarterly price changes in the target are already known at the origin. The networks above cannot see this, because their inputs are year-over-year rates. The anchored networks predict the difference between inflation and the seasonal-mean forecast (Section 4.3), which contains the known changes. The target is standardised, weight decay is 0.01, and the number of steps (5 to 80) is the one with the lowest error on the last eight training origins. Three networks use this design: the GCN, the Temporal Graph model and an attention network that sees all four quarters. Its weights on other countries are a softmax of a learned score plus the log of the graph weight. With equal weights it learns its links freely, and with import shares it starts from trade.

**Global VAR.** Each country has a small model for its inflation and energy inflation, with their first lags and the current and lagged foreign averages of both, solved jointly (Pesaran et al., 2004). The coefficients have a Minnesota-type prior whose tightness maximises the marginal likelihood (Giannone et al., 2015).

**Seasonal network autoregression.** Quarterly log price changes, less the country's average for the season, follow

$$x_{it} = \phi_i x_{i,t-1} + \beta \sum_j w_{ij,t-1}\, x_{j,t-1} + e_{it}.$$

This is a GNAR(1,[1]) model (Knight et al., 2020). Forecasts are iterated and added up to a year-over-year rate. Without links it is a seasonal AR(1) for each country.

**Linear regressions.** Twelve direct regressions of $\pi_{i,t+h}$ on one or two own lags, with or without energy inflation, and with coefficients that are pooled, pooled with country intercepts, or separate for each country. The links add the partners' average of the same variables.

## 4.3 Models without links

Fifteen further models use no graph. Six are simple: a constant 2%, persistence, ARIMA (an AR($p$) with $p \le 4$ chosen by AIC), exponential smoothing, the **seasonal mean** and an autoregression with the EU average. The seasonal mean keeps the price changes already known at the origin and replaces each unknown one by the country's average change for that season. The autoregression with the EU average has one AR(1) for the seasonally adjusted price change averaged over the 27 countries and one per country for its deviation from that average. Four are linear models of the whole panel: an unrestricted VAR(1), a VAR(1) with a ridge penalty, a dynamic factor model, and a Bayesian VAR with four lags and a Minnesota prior (Litterman, 1986; Bańbura et al., 2010). Five are pooled machine-learning models: ridge regression, gradient boosting, an MLP, an LSTM and a temporal convolutional network (TCN). Appendix B lists the settings.

## 4.4 Tests

The loss is the absolute error averaged over countries and seeds at each origin, so each test uses 32 to 35 loss differences. We use the test of Diebold and Mariano (1995) with fixed-smoothing critical values (Coroneo and Iacone, 2020), Bartlett weights and a bandwidth of $\sqrt{n}$, because the usual critical values can reject too often in samples of this size. Confidence intervals are at the 95% level and use the same critical values. They hold for one comparison at a time.

A model without links is nested in the model with links. The larger model pays for estimating coefficients that may be zero, so it can lose in realised accuracy even if the links carry information. We therefore add the test of Clark and West (2007), which corrects squared errors for that cost. It is one-sided and also uses fixed-smoothing critical values. Tuning, shrinkage and early stopping make some pairs only approximately nested.

These tests and controls answer three questions:

1.  Do links lower the realised error? (Import shares against no links, Diebold-Mariano.)
2.  Does foreign inflation carry information? (Links against no links, Clark-West.)
3.  Do trade weights matter? (Import shares against equal weights, Diebold-Mariano.)

P-values are adjusted within families by the method of Benjamini and Hochberg (1995). A result is significant if its adjusted p-value is below 0.05.

**Common and relative errors.** At each origin the average error over the 27 countries is the common part, and each country's deviation from it is the relative part. The common part shows whether a model gets the level of European inflation right. A bilateral trade channel should show up in the relative part.

## 4.5 A positive control

A null result means little if the models could not have found a spillover. We simulate panels from the seasonal network autoregression with the actual import shares, seasonal patterns and size of country shocks, and a spillover $\beta$ of 0, 0.3 or 0.6. In the calm design the common shock has its size from before 2021. In the surge design the common path is the actual one, including 2021 to 2023. The surge panels therefore share a single surge and differ only in the shocks to countries. Simulated energy inflation has no spillover, and its common shocks are of the same kind, so in the surge design it moves with inflation, as it did in the data.

Each design has 100 panels, which go through the same code as the actual data at $h = 1$. To limit computing time, the networks use two seeds and are trained again once a year. We count how often import shares give a significantly lower error at the 5% level, against no links and against equal weights.

The own lag $\phi$ is 0.3 in the main simulations. This was a judgement. The network autoregression estimated on the whole actual sample has an average own lag of 0.05. For the network autoregression, which generated the panels and so has the best chance of finding the spillover, we therefore repeat the simulation with 0.15 and 0.05, and also count how often other tests find the spillover.

## 4.6 The spillover in the data

We also estimate $\beta$ in the actual panel, by least squares of seasonally adjusted price changes on each country's own lag and the import-weighted lag of its partners. Quarter effects remove everything common to all countries, so only the trade pattern identifies the coefficient. Standard errors are clustered by quarter. As a placebo we relabel the trade partners at random 1,999 times and count how often the t-statistic is at least as large as the actual one in absolute value. We also let the coefficient differ between 2021Q3 to 2023Q4 and all other quarters.

A second version uses monthly data from 2011 to 2025. We drafted it for a later test on unseen data (Section 6.4). It has 23 countries, without the Baltic countries and Romania, and explains inflation one month ahead by import-weighted partner inflation. The controls are own inflation at five lags, distance-weighted foreign inflation, month effects and country-by-calendar-month effects. The import shares come from the four complete quarters before each month. The errors allow for correlation over 12 months, and the placebo is the same as for the quarterly regression. The monthly regression was chosen after many tries on these data, so its p-values are too small. Both regressions are in-sample and exploratory. They measure association and not the ability to forecast.

## 4.7 Status of the design

The test period was known to us throughout, so nothing here is a test on unseen data. The benchmark networks, their three other training settings, the twelve regressions and the tests against equal weights were fixed in a protocol before we saw any 27-country result, but after results for 20 of the countries. The tuned networks, the Bayesian VAR and the global VAR were added after the 27-country results, under a second protocol. The anchored networks, the seasonal network autoregression, the split of errors, the Clark-West tests and the simulation came last. We added them after an internal critical review of a draft, and after seeing rough versions of some of them. The tests in Table 8, the regression in Section 5.6 and the autoregression with the EU average were added after a second internal review, when the simulation results and rough versions of these checks were known. The monthly regression is older than the 27-country results and was added to the paper after a third internal review, together with a new version for all 27 countries. A fourth one led us to use the same placebo test in both regressions. The three protocols are in the repository. We report every forecasting model that was run, but not every version of the monthly regression that was tried.

# 5. Results

## 5.1 Accuracy without links

Table 2 compares all models without links. The autoregression with the EU average has the lowest MAE at $h = 1$ and $h = 2$, just ahead of a seasonal AR(1) for each country, and the seasonal mean at $h = 4$. All three work with quarterly price changes, so they keep the changes that are already known at the origin. The two autoregressions do not differ significantly (p-values of 0.32, 0.62 and 0.40). The seasonal AR(1) has a lower MAE than every network, with or without links. Against the 13 networks without links the unadjusted p-values run from 0.006 to 0.51, and after adjustment none is below 0.15.

No network without links is significantly more accurate than persistence or ARIMA. The benchmark networks have a higher MAE than the seasonal mean at every horizon. For the Temporal Graph model the gap is 0.68, 0.45 and 0.26 points, with unadjusted p-values of 0.04, 0.01 and 0.01. None of the 432 tests of the benchmark networks against nine other models is significant after adjustment (smallest adjusted p-value 0.30), and neither is any of the 96 tests against the Bayesian VAR and the global VAR (0.53).

The anchored networks also know the realised price changes. Their MAE at $h = 1$ is lower than that of the benchmark networks (1.65 to 1.71 against 1.93 and 2.05), but above the seasonal mean (1.38). At $h = 4$ it is higher than that of the benchmark networks. With so few training quarters, the networks do not improve on the forecast from which they start.

**Table 2: Forecast errors of all models without links, 2017Q1--2025Q3**

<!-- table 2 -->

| Model | MAE 1 | MAE 2 | MAE 4 | Median 1 | Median 2 | Median 4 | RMSE 1 | RMSE 2 | RMSE 4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AR with EU average | **1.204** | **1.854** | 2.847 | 0.759 | 1.134 | 1.219 | **1.888** | **2.954** | 4.642 |
| Seasonal AR(1) | 1.264 | 1.887 | 2.738 | 0.769 | 1.039 | 1.076 | 2.077 | 3.171 | 4.722 |
| Seasonal mean | 1.379 | 1.957 | **2.600** | **0.641** | **0.799** | **0.970** | 2.407 | 3.428 | 4.493 |
| ARIMA | 1.629 | 2.414 | 3.636 | 1.032 | 1.400 | 2.043 | 2.576 | 3.910 | 6.014 |
| Anchored attention | 1.648 | 2.815 | 4.654 | 0.916 | 1.499 | 2.817 | 2.590 | 4.404 | 6.683 |
| Anchored GCN | 1.673 | 2.719 | 3.970 | 0.885 | 1.461 | 2.278 | 2.694 | 4.349 | 5.851 |
| Anchored Temporal Graph | 1.712 | 2.991 | 4.100 | 0.925 | 1.502 | 2.624 | 2.656 | 4.668 | 5.868 |
| Minnesota BVAR | 1.720 | 2.842 | 5.056 | 1.151 | 1.669 | 1.829 | 2.621 | 4.437 | 8.293 |
| Persistence | 1.731 | 2.430 | 3.470 | 0.820 | 1.202 | 1.614 | 2.747 | 3.828 | 5.398 |
| ETS | 1.732 | 2.431 | 3.471 | 0.820 | 1.200 | 1.618 | 2.748 | 3.830 | 5.400 |
| Dynamic Factor | 1.863 | 2.443 | 3.353 | 0.902 | 1.258 | 1.490 | 2.880 | 3.825 | 5.205 |
| Shrinkage VAR | 1.903 | 3.070 | 5.415 | 1.566 | 2.336 | 4.090 | 2.845 | 4.858 | 10.284 |
| GCN | 1.933 | 2.758 | 3.645 | 1.264 | 1.434 | 1.546 | 3.206 | 4.696 | 5.809 |
| MLP | 1.952 | 2.851 | 3.748 | 1.391 | 1.402 | 1.562 | 3.140 | 4.781 | 5.939 |
| Global VAR | 1.986 | 3.044 | 5.175 | 1.061 | 1.336 | 1.718 | 3.407 | 5.516 | 10.881 |
| Temporal Graph | 2.054 | 2.405 | 2.863 | 1.085 | 1.173 | 1.216 | 3.572 | 4.079 | 4.697 |
| Tuned GCN | 2.107 | 3.129 | 3.468 | 1.175 | 1.674 | 1.915 | 3.460 | 5.096 | 5.394 |
| TCN | 2.143 | 3.080 | 3.590 | 0.984 | 1.205 | 1.993 | 3.655 | 5.237 | 5.472 |
| Ridge | 2.174 | 3.288 | 4.222 | 1.032 | 1.281 | 2.071 | 3.529 | 5.345 | 6.331 |
| Gradient Boosting | 2.244 | 3.302 | 4.003 | 1.192 | 1.526 | 2.585 | 3.625 | 5.028 | 5.640 |
| LSTM | 2.256 | 2.549 | 3.011 | 1.205 | 1.245 | 1.347 | 3.777 | 4.254 | 4.826 |
| Tuned Temporal Graph | 2.318 | 3.402 | 3.599 | 1.070 | 1.397 | 1.622 | 3.886 | 5.600 | 5.456 |
| Constant 2% | 2.484 | 2.536 | 2.647 | 1.187 | 1.219 | 1.277 | 4.256 | 4.315 | **4.442** |
| VAR | > 1,000 | > 1,000 | > 1,000 | 2.100 | 3.381 | 6.680 | > 1,000 | > 1,000 | > 1,000 |

<!-- end table 2 -->

*Notes: The number after each measure is the horizon. Sorted by the MAE at $h = 1$. The median is the MAE at the median origin. For networks, errors are averaged over 20 seeds. The lowest value in each column is in bold. The VAR(1) has 28 coefficients per country and explodes at some early origins; we report it but do not test it.*

## 5.2 Links and the realised error

Table 3 shows what happens to the MAE when import shares are added. It rises in 41 of 45 comparisons. The exceptions are the global VAR at $h = 1$, the seasonal network autoregression at $h = 1$ and $h = 2$, and the tuned Temporal Graph model at $h = 2$. No difference in either direction is significant; the smallest adjusted p-value is 0.42. The twelve linear regressions, a family of their own, are in Table A4. With links, their MAE is higher in 32 of 36 cases.

**Table 3: Change in MAE from adding import shares to a model without links (percentage points)**

<!-- table 3 -->

| Model | h=1 | h=2 | h=4 |
| :--- | ---: | ---: | ---: |
| GCN | +0.43 [-0.42, 1.28] | +0.65 [-0.64, 1.93] | +0.55 [-0.47, 1.58] |
| GCN, scaled target | +0.02 [-0.19, 0.23] | +0.34 [-0.44, 1.12] | +0.70 [-0.45, 1.85] |
| GCN, 100 steps | +0.19 [-0.22, 0.60] | +0.63 [-0.53, 1.78] | +0.98 [-0.63, 2.59] |
| GCN, both changes | +0.20 [-0.20, 0.60] | +0.89 [-0.81, 2.59] | +2.29 [-1.37, 5.94] |
| Temporal Graph | +0.02 [-0.03, 0.06] | +0.04 [-0.04, 0.11] | +0.10 [-0.04, 0.24] |
| Temporal Graph, scaled target | +0.04 [-0.13, 0.22] | +0.07 [-0.12, 0.27] | +0.77 [-0.33, 1.87] |
| Temporal Graph, 100 steps | +0.08 [-0.22, 0.37] | +0.16 [-0.18, 0.50] | +0.64 [-0.44, 1.72] |
| Temporal Graph, both changes | +0.43 [-0.29, 1.16] | +1.05 [-0.33, 2.43] | +1.70 [-0.92, 4.32] |
| Tuned GCN | +0.48 [-0.49, 1.44] | +0.61 [-0.65, 1.88] | +1.55 [-0.77, 3.87] |
| Tuned Temporal Graph | +0.05 [-0.57, 0.67] | -0.01 [-1.06, 1.05] | +1.05 [-0.79, 2.89] |
| Anchored GCN | +0.15 [-0.14, 0.44] | +0.67 [-0.60, 1.94] | +1.34 [-1.09, 3.77] |
| Anchored Temporal Graph | +0.07 [-0.37, 0.50] | +0.55 [-0.57, 1.67] | +2.07 [-1.02, 5.16] |
| Anchored attention | +0.21 [-0.22, 0.65] | +0.54 [-0.41, 1.50] | +1.14 [-0.51, 2.80] |
| Global VAR | -0.22 [-0.65, 0.21] | +0.01 [-0.50, 0.53] | +1.33 [-1.32, 3.98] |
| Seasonal network AR | -0.08 [-0.22, 0.06] | -0.09 [-0.29, 0.10] | +0.07 [-0.22, 0.37] |

<!-- end table 3 -->

*Notes: Positive values mean a higher error with links. Brackets hold 95% confidence intervals with fixed-smoothing critical values, for one comparison at a time. Bold: significant after adjustment within the family of tests (78 tests for the two benchmark networks on all graphs, 36 for the other training settings, 18 for the tuned networks and the global VAR, 24 for the anchored networks and the network autoregression).*

The intervals are wide. For the benchmark GCN at $h = 1$ the interval runs from $-0.42$ to 1.28 on an MAE of 1.93, so a gain of a fifth cannot be excluded. The interval of the benchmark Temporal Graph model is narrow, but this says little about spillovers. After 30 training steps that network responds weakly to all its inputs: when known average inflation is one point higher, its average forecast at $h = 1$ is 0.37 points higher, against 1.12 in the GCN. In its other training settings, the intervals are four to 16 times as wide at $h = 1$.

The result depends slightly on the loss. In root mean squared error, the benchmark Temporal Graph model is better with links at $h = 1$ and $h = 2$, by 0.01 points.

Table 4 compares import shares with equal weights. The benchmark Temporal Graph model has a significantly lower error with import shares at $h = 2$, by 0.02 points or 1% of its MAE. Export shares and undirected trade give gains of the same size (Table A3). For import shares, the only graph we ran in the other training settings, the gain is not found there: the difference is between $+0.01$ and $+0.63$. Over all model versions, import shares have the higher error in 33 of 45 comparisons.

**Table 4: Change in MAE from replacing equal weights by import shares (percentage points)**

<!-- table 4 -->

| Model | h=1 | h=2 | h=4 |
| :--- | ---: | ---: | ---: |
| GCN | +0.01 [-0.06, 0.08] | +0.03 [-0.09, 0.15] | +0.06 [-0.13, 0.25] |
| GCN, scaled target | +0.03 [-0.05, 0.10] | +0.17 [-0.14, 0.47] | +0.55 [-0.41, 1.50] |
| GCN, 100 steps | +0.16 [-0.14, 0.45] | +0.34 [-0.27, 0.95] | +0.80 [-0.61, 2.21] |
| GCN, both changes | +0.31 [-0.27, 0.90] | +0.77 [-0.69, 2.24] | +2.46 [-1.74, 6.66] |
| Temporal Graph | -0.02 [-0.03, -0.01] | **-0.02 [-0.04, -0.01]** | -0.04 [-0.08, 0.01] |
| Temporal Graph, scaled target | -0.01 [-0.03, 0.01] | +0.01 [-0.09, 0.10] | +0.27 [-0.42, 0.96] |
| Temporal Graph, 100 steps | -0.00 [-0.07, 0.07] | +0.08 [-0.12, 0.27] | +0.34 [-0.43, 1.11] |
| Temporal Graph, both changes | +0.28 [-0.13, 0.70] | +0.63 [-0.18, 1.43] | +0.61 [-0.59, 1.82] |
| Tuned GCN | +0.13 [-0.20, 0.47] | -0.67 [-2.44, 1.11] | -1.31 [-4.98, 2.35] |
| Tuned Temporal Graph | +0.27 [-0.30, 0.84] | +0.15 [-0.47, 0.77] | +0.61 [-0.54, 1.77] |
| Anchored GCN | +0.04 [-0.04, 0.12] | +0.37 [-0.39, 1.14] | +0.55 [-0.63, 1.73] |
| Anchored Temporal Graph | +0.01 [-0.12, 0.14] | +0.24 [-0.31, 0.79] | +0.39 [-0.30, 1.08] |
| Anchored attention | -0.00 [-0.11, 0.10] | +0.08 [-0.15, 0.32] | +0.22 [-0.19, 0.62] |
| Global VAR | -0.01 [-0.38, 0.36] | +0.05 [-0.87, 0.97] | +0.51 [-2.47, 3.48] |
| Seasonal network AR | -0.00 [-0.04, 0.03] | -0.05 [-0.15, 0.05] | -0.10 [-0.32, 0.13] |

<!-- end table 4 -->

*Notes: As Table 3. Negative values mean that import shares do better than equal weights.*

## 5.3 Common and country-specific errors

Table 5 splits the change in the MAE. The common part is the size of the average error over the 27 countries, and the relative part is what remains.

**Table 5: Effect of links on the common and the relative part of the error (percentage points)**

<!-- table 5 -->

| Model | Common 1 | Common 2 | Common 4 | Relative 1 | Relative 2 | Relative 4 | Weights 1 | Weights 2 | Weights 4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GCN | +0.50 | +0.67 | +0.56 | -0.03 | -0.05 | -0.06 | +0.06 | +0.07 | +0.07 |
| GCN, scaled target | +0.01 | +0.39 | +0.70 | -0.12 | -0.18 | -0.12 | +0.04 | +0.07 | +0.02 |
| GCN, 100 steps | +0.17 | +0.66 | +0.98 | -0.10 | -0.17 | -0.12 | +0.07 | +0.11 | +0.02 |
| GCN, both changes | +0.24 | +0.94 | +2.29 | -0.11 | -0.22 | -0.14 | +0.09 | +0.16 | +0.13 |
| Temporal Graph | +0.04 | +0.05 | +0.12 | +0.02 | +0.02 | +0.00 | +0.00 | +0.00 | -0.01 |
| Temporal Graph, scaled target | +0.08 | +0.11 | +0.89 | -0.02 | -0.07 | -0.20 | +0.03 | +0.06 | +0.00 |
| Temporal Graph, 100 steps | +0.15 | +0.28 | +0.78 | -0.00 | -0.06 | -0.15 | +0.04 | +0.09 | -0.00 |
| Temporal Graph, both changes | +0.49 | +1.33 | +1.98 | +0.10 | +0.09 | -0.32 | +0.08 | +0.08 | +0.02 |
| Tuned GCN | +0.56 | +0.66 | +1.52 | -0.08 | -0.10 | +0.17 | +0.02 | +0.06 | +0.10 |
| Tuned Temporal Graph | +0.06 | +0.04 | +1.17 | -0.01 | -0.02 | -0.05 | +0.05 | -0.03 | +0.09 |
| Anchored GCN | +0.16 | +0.73 | +1.35 | -0.02 | +0.01 | +0.03 | +0.04 | +0.10 | +0.08 |
| Anchored Temporal Graph | +0.03 | +0.59 | +2.33 | +0.07 | +0.08 | -0.27 | +0.04 | +0.16 | +0.04 |
| Anchored attention | +0.31 | +0.66 | +1.39 | -0.08 | -0.16 | -0.17 | +0.01 | +0.02 | +0.09 |
| Global VAR | +0.01 | +0.43 | +1.97 | -0.27 | -0.41 | -0.77 | -0.03 | +0.00 | +0.18 |
| Seasonal network AR | +0.03 | +0.13 | +0.19 | -0.08 | -0.14 | -0.17 | +0.00 | +0.00 | +0.01 |

<!-- end table 5 -->

*Notes: The number after each label is the horizon. "Common" and "Relative" compare import shares with no links. "Weights" compares import shares with equal weights on the relative part. The smallest unadjusted p-values in the three groups are 0.10, 0.08 and 0.09, so no difference is significant.*

The common part is higher with links in all 45 comparisons. In the benchmark GCN it increases by 0.50, 0.67 and 0.56 points, or 32%, 27% and 16%. Figure 1 shows that almost all of this comes from 2022 and 2023. Average inflation had never been above 3.4% before 2021Q4 and then reached 12.5%, so forecasts at the peak extrapolate. The GCN follows known average inflation more than one for one, with a slope of 1.12 at $h = 1$. Links add a second input that moves with common inflation, and the slope becomes 1.62. The highest average forecast is 23.3% with links and 16.3% without. In 31 of the 45 comparisons more than half of the increase in the common part comes from the eight origins in 2022 and 2023. The versions of the Temporal Graph model are the main exceptions: there the increase is spread over more origins.

![Top: average inflation in the last quarter known at each origin. Below: change in the MAE at $h = 1$ from adding import shares to the two benchmark networks, split into the common and the relative part.](paper/figures/gap_over_time.png){#fig:gap width=80%}

The relative part is lower with links in 35 of 45 comparisons. The reduction is about 3% in the benchmark GCN, 9% to 12% in the network autoregression and 21% to 23% in the global VAR. The smallest unadjusted p-value is 0.08.

This gain does not depend on trade weights. On the relative part, import shares do worse than equal weights in 41 of 45 comparisons. With equal weights, the partner average differs between countries only because each leaves out its own inflation (Section 3.3), so it carries no information about who trades with whom.

The gain has a simpler source. A model without links has one coefficient for a country's past inflation, which must describe both the persistent common part and the less persistent deviation from it. An average of the partners stands in for the common part, so the own lag is free to describe the deviation. In the network autoregression, estimated on the whole sample, the average own lag falls from 0.55 without links to 0.04 with equal weights.

The autoregression with the EU average does the same without a network. Its relative error is 0.78, 1.01 and 1.27 at $h = 1, 2, 4$. The network autoregression has 0.85, 1.13 and 1.52 without links and 0.77, 0.99 and 1.35 with import shares. The EU average alone thus gives 84% and 91% of the gain at the first two horizons and more than all of it at the third. On the total error, the network autoregression with import shares is ahead of it by 0.02, 0.06 and 0.03 points, and none of these differences is significant (p-values of 0.28, 0.16 and 0.61).

The 45 comparisons use the same outcomes, and many use the same network. Their agreement in sign is a description of this sample and not 45 independent results.

## 5.4 Do links carry information?

A model with links can forecast worse because it estimates more coefficients, even if the links are informative. The Clark-West test corrects for this. Table 6 gives the p-values.

After adjustment no test is significant; the smallest adjusted p-value is 0.27. Before adjustment, 39 of the 126 p-values are below 0.10, mainly for the global VAR, the network autoregression and linear regressions with two lags. This is a weak sign that foreign inflation carries some information in linear models. It is as strong with equal weights (20 p-values) as with import shares (19). The benchmark networks show no such sign.

**Table 6: Clark-West tests of models with links against the same model without links (p-values)**

<!-- table 6 -->

| Model | Import h=1 | Import h=2 | Import h=4 | Equal h=1 | Equal h=2 | Equal h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| GCN | 0.749 | 0.823 | 0.849 | 0.768 | 0.829 | 0.856 |
| Temporal Graph | 0.142 | 0.216 | 0.818 | 0.262 | 0.362 | 0.914 |
| Tuned GCN | 0.722 | 0.812 | 0.889 | 0.621 | 0.228 | 0.157 |
| Tuned Temporal Graph | 0.115 | 0.155 | 0.626 | 0.096 | 0.082 | 0.028 |
| Anchored GCN | 0.818 | 0.881 | 0.886 | 0.653 | 0.857 | 0.866 |
| Anchored Temporal Graph | 0.340 | 0.619 | 0.916 | 0.160 | 0.401 | 0.912 |
| Anchored attention | 0.124 | 0.366 | 0.871 | 0.135 | 0.330 | 0.880 |
| Global VAR | 0.087 | 0.101 | 0.126 | 0.095 | 0.108 | 0.123 |
| Seasonal network AR | 0.084 | 0.090 | 0.107 | 0.084 | 0.090 | 0.097 |
| Pooled, 1 lag | 0.740 | 0.833 | 0.911 | 0.809 | 0.864 | 0.888 |
| Pooled, 1 lag, energy | 0.118 | 0.814 | 0.922 | 0.114 | 0.127 | 0.212 |
| Pooled, 2 lags | 0.081 | 0.267 | 0.656 | 0.067 | 0.122 | 0.244 |
| Pooled, 2 lags, energy | 0.060 | 0.056 | 0.042 | 0.059 | 0.062 | 0.032 |
| Country intercepts, 1 lag | 0.562 | 0.748 | 0.861 | 0.588 | 0.772 | 0.881 |
| Country intercepts, 1 lag, energy | 0.072 | 0.681 | 0.924 | 0.111 | 0.124 | 0.219 |
| Country intercepts, 2 lags | 0.079 | 0.174 | 0.481 | 0.068 | 0.117 | 0.392 |
| Country intercepts, 2 lags, energy | 0.058 | 0.053 | 0.044 | 0.056 | 0.059 | 0.028 |
| By country, 1 lag | 0.078 | 0.204 | 0.134 | 0.088 | 0.131 | 0.144 |
| By country, 1 lag, energy | 0.086 | 0.104 | 0.427 | 0.100 | 0.112 | 0.141 |
| By country, 2 lags | 0.065 | 0.098 | 0.121 | 0.069 | 0.102 | 0.126 |
| By country, 2 lags, energy | 0.059 | 0.057 | 0.071 | 0.065 | 0.067 | 0.077 |

<!-- end table 6 -->

*Notes: One-sided, on squared errors of seed-averaged forecasts, with fixed-smoothing critical values. Small values suggest that foreign inflation helps. The p-values are unadjusted. Bold would mark significance after adjustment over all 126 tests; the smallest adjusted p-value is 0.27. The last twelve rows are the linear regressions.*

## 5.5 Could the models have found a spillover?

Table 7 shows how often import shares give a significantly lower error in the simulated panels.

With the surge, no model finds a spillover against no links, whatever its size, in any of the 300 panels. These panels share the actual common path, so this is a statement about one surge and not about 300. With $\beta = 0.6$, the network autoregression that generated the panels has an error that is 5.3% lower on average with links. The gain varies so much between origins that it is never significant.

With calm shocks, most models find only a strong spillover, and most often miss it. With $\beta = 0.6$ the network autoregression finds it in 57% of panels, the GCN in 36% and the other networks in 3% to 9%. The GCN also has 9% false alarms without a spillover. With $\beta = 0.3$ no model finds it in more than 5%. Import shares are significantly better than equal weights in at most 17% of panels, whatever the design or model.

A higher error with links is no evidence against a spillover. In surge panels without one, links raise the MAE of the GCN by 23% on average. On the actual data, with the training scheme of the simulation, the increase is also 23%. About two thirds of the simulated increase depends on energy inflation, which follows the surge as it did in the data. With calm energy inflation the increase is 8%.

**Table 7: Simulated panels: change in MAE from import shares in percent, and share of panels with a significant gain**

<!-- table 7 -->

| Model | Calm b=0 | Calm b=0.3 | Calm b=0.6 | Surge b=0 | Surge b=0.3 | Surge b=0.6 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal network AR, no links | +0.3 (0%) | -1.7 (5%) | -11.6 (57%) | -1.6 (0%) | -3.1 (0%) | -5.3 (0%) |
| Seasonal network AR, equal weights | +0.1 (1%) | -0.3 (5%) | -1.4 (17%) | -0.1 (0%) | -0.8 (5%) | -1.9 (14%) |
| GCN, no links | +0.2 (9%) | +0.4 (2%) | -12.8 (36%) | +23.1 (0%) | +22.7 (0%) | +16.4 (0%) |
| GCN, equal weights | +0.1 (2%) | -0.1 (2%) | -1.1 (10%) | +0.0 (1%) | +0.1 (4%) | -1.3 (13%) |
| Temporal Graph, no links | +1.0 (0%) | +0.7 (4%) | -0.8 (9%) | +2.3 (0%) | +2.3 (0%) | +1.3 (0%) |
| Temporal Graph, equal weights | +0.1 (5%) | -0.6 (11%) | -1.0 (11%) | +0.1 (3%) | -0.1 (1%) | -0.9 (10%) |
| Anchored GCN, no links | +1.6 (1%) | +2.4 (1%) | -0.3 (4%) | +11.6 (0%) | +12.0 (0%) | +10.0 (0%) |
| Anchored GCN, equal weights | -0.2 (0%) | -0.9 (3%) | -2.8 (1%) | -0.1 (0%) | +0.1 (1%) | -0.1 (0%) |
| Anchored Temporal Graph, no links | +1.9 (0%) | +2.8 (1%) | +0.3 (4%) | +7.3 (0%) | +7.2 (0%) | +6.4 (0%) |
| Anchored Temporal Graph, equal weights | -1.5 (0%) | -1.4 (1%) | -2.8 (6%) | -2.3 (1%) | -1.9 (3%) | -1.4 (4%) |
| Anchored attention, no links | +3.0 (0%) | +3.5 (0%) | +2.7 (3%) | +16.9 (0%) | +15.0 (0%) | +10.6 (0%) |
| Anchored attention, equal weights | -0.4 (1%) | -1.5 (3%) | -1.3 (2%) | -3.9 (1%) | -2.4 (1%) | -3.4 (2%) |

<!-- end table 7 -->

*Notes: 100 panels per design, $h = 1$, 35 origins. $b$ is the size of the spillover $\beta$. Each cell shows the average change in the MAE against the version named in the row and, in brackets, how often import shares are significantly better at the unadjusted 5% level.*

Table 8 compares the tests, using the network autoregression.

**Table 8: Simulated panels: how often each test finds the spillover**

<!-- table 8 -->

| Test | Calm b=0 | Calm b=0.3 | Calm b=0.6 | Surge b=0 | Surge b=0.3 | Surge b=0.6 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| MAE, against no links | 0% | 5% | 57% | 0% | 0% | 0% |
| MAE without 2022-23, against no links | 0% | 7% | 50% | 1% | 0% | 17% |
| Relative, against no links | 2% | 33% | 90% | 12% | 32% | 58% |
| Relative, against equal weights | 0% | 8% | 29% | 0% | 3% | 33% |
| Clark-West, import shares | 4% | 40% | 90% | 0% | 0% | 13% |
| Clark-West, equal weights | 2% | 33% | 89% | 0% | 0% | 5% |
| In-sample regression, clustered errors | 1% | 79% | 100% | 4% | 83% | 100% |
| In-sample regression, placebo | 1% | 73% | 100% | 3% | 79% | 100% |
| Relative, against no links, own lag 0.15 | 3% | 36% | 85% | 34% | 53% | 71% |
| Relative, against equal weights, own lag 0.15 | 0% | 6% | 28% | 0% | 1% | 29% |
| Relative, against no links, own lag 0.05 | 5% | 38% | 82% | 48% | 67% | 79% |
| Relative, against equal weights, own lag 0.05 | 1% | 5% | 26% | 0% | 1% | 15% |

<!-- end table 8 -->

*Notes: The model is the network autoregression that generated the panels, with import shares except in the row for equal weights. 100 panels per design. The own lag $\phi$ is 0.3 unless the row says otherwise. Each cell shows how often the test is significant in the direction of a gain at the unadjusted 5% level. With $b = 0$ this is the rate of false alarms. The regression is described in Section 4.6.*

With the surge in the sample, the usual comparison of forecasts has no power, and leaving out 2022 and 2023 helps little. The Clark-West test finds a strong spillover in 13% of surge panels. It says nothing about trade: with calm shocks it is significant almost as often when equal weights replace the import shares that generated the data.

The relative error against no links is misleading. With the surge it falls even without a spillover, for the reason given in Section 5.3. It then gives false alarms in 12% of panels with an own lag of 0.3, and in 34% and 48% with 0.15 and 0.05. The comparison with equal weights has almost no false alarms. It finds a strong spillover in 15% to 33% of surge panels.

In the actual sample at $h = 1$, import shares raise the relative error of the network autoregression by 0.6% against equal weights. With an own lag of 0.3, a change at least this high occurs in 25 of 100 surge panels without a spillover, in 4 with $\beta = 0.3$ and in none with $\beta = 0.6$. With the lower own lags the counts are 52 and 64 without a spillover, and at most 2 with $\beta = 0.6$. This weighs against a strong spillover of this form.

Two tests do worse at the own lag estimated from the data. With 0.05, the Clark-West test finds a strong spillover in none of the surge panels, and the comparison without 2022 and 2023 in 6%.

## 5.6 How large is the spillover in the data?

The regression on differences between countries has the most power in Table 8. It finds a spillover of 0.3 in about 80% of panels and one of 0.6 in all of them, with or without the surge. Judged by the placebo instead of clustered errors, the rates are nearly the same. Table 9 applies it to the actual data and adds the monthly regression.

**Table 9: In-sample estimates of the spillover from import partners**

<!-- table 9 -->

| Sample | Periods | Spillover | Placebo p |
| :--- | ---: | ---: | ---: |
| Quarterly, all quarters | 62 | 0.30 [0.02, 0.58] | 0.09 |
| Quarterly, before 2021 | 42 | 0.06 [-0.31, 0.42] | 0.80 |
| Quarterly, without 2021Q3-2023Q4 | 51 | 0.14 [-0.19, 0.48] | 0.47 |
| Quarterly, without the Baltic countries | 62 | 0.22 [-0.03, 0.48] | 0.17 |
| Quarterly, outside 2021Q3-2023Q4 | 62 | 0.11 [-0.23, 0.45] |  |
| Quarterly, inside 2021Q3-2023Q4 | 62 | 0.45 [0.08, 0.83] |  |
| Quarterly, difference | 62 | 0.34 [-0.13, 0.82] |  |
| Monthly, all items, 2011-2025 | 178 | 0.23 [0.10, 0.37] | 0.02 |
| Monthly, all items, 2011-2020 | 119 | 0.33 [0.09, 0.57] | 0.07 |
| Monthly, all items, 2021-2025 | 59 | 0.17 [0.01, 0.32] | 0.25 |
| Monthly, core, 2011-2025 | 178 | 0.33 [0.15, 0.50] | 0.02 |
| Monthly, all items, 2011-2025, 27 countries | 178 | 0.35 [0.21, 0.49] | 0.003 |

<!-- end table 9 -->

*Notes: 95% confidence intervals in brackets. Errors are clustered by quarter in the quarterly rows and allow for correlation over 12 months in the monthly rows. The placebo p-value is the share of 1,999 random relabellings of the trade partners with a t-statistic at least as large in absolute value. The reserved test (Section 6.4) will use a one-sided version. The fourth row leaves out the Baltic countries as importers. Rows five to seven come from one regression.*

On quarterly data the estimate is 0.30, and the interval from 0.02 to 0.58 only just excludes zero at one end and 0.6 at the other. It is probably too narrow: in 9% of the placebo draws the t-statistic is at least as large, against 4% by the clustered errors. The estimate is 0.45 in the surge and 0.11 outside it. The difference has a t-statistic of 1.5, so the data do not show that the spillover depends on the surge. The estimate of 0.06 before 2021 is no evidence against a spillover in those years, because its interval reaches 0.42.

The monthly estimate is 0.23, with an interval from 0.10 to 0.37, and it passes the placebo test. For core inflation, which leaves out energy and food, it is 0.33. With all 27 countries it is 0.35. These p-values are too small, because the monthly regression was selected on the same data.

All estimates for the full period are positive. The estimates by period are too imprecise to show whether the spillover changed over time. Countries that respond alike to common shocks may also trade more with each other, which would look the same as a spillover. We read the estimates as a hypothesis for a test on other data. In the forecasts, import shares did not measurably improve on equal weights, but that comparison finds a spillover of 0.3 in at most 11% of simulated panels, whatever the model.

# 6. Discussion

## 6.1 Interpretation

The split of the error shows two effects of links between countries. Inflation in the EU is largely common, so any average of other countries is mostly a measure of the common level. A model that receives it has a second, strongly correlated input for that level. When inflation leaves the range of the training data, the two inputs are extrapolated together, and the error in the level grows. On differences between countries, the average error is slightly lower with links in most models. The first effect is larger, so the total error is higher.

Neither effect needs trade data. In the benchmark networks equal weights raise the common part by about as much, and in almost all models they do at least as well on the relative part. This agrees with the results of Kabukçuoğlu and Martínez-García (2018) and Dewachter et al. (2012) for linear models. The trade pattern does contain a separate signal (Section 3.3), but it is small, and the models here do not turn it into better forecasts.

The simulated panels limit what a comparison of forecasts can say. With one surge in the sample, a comparison with no links would not have found even a strong spillover, and it would have shown the higher error of the GCN without one. The main result therefore concerns forecasts: in this sample, adding trade links to these models did not improve them. The regressions in Section 5.6 are the better guide to the spillover itself. They point to a positive one, but with wide intervals and after a search on the same data.

In a study of an economic network, a lower or higher error against a model without links says little about the network, because any average of other countries changes the error in the common part and in the relative part. The comparison with equal weights on the relative part had almost no false alarms in our simulations, and its power should be reported next to it.

## 6.2 Comparison with other studies

Angelopoulos et al. (2026) report that a pooled neural network forecasts inflation in the euro area better than ARIMA and a naive forecast in almost all countries and horizons. None of our networks without links is significantly more accurate than ARIMA, although some have a lower MAE, mostly at $h = 4$ (Table 2). The two results may not be comparable, because the targets appear to differ: the working-paper version of their study lists the price index (2015 = 100), and we forecast the year-over-year rate. The forecast distances differ too, with one, two and four quarters after the last observed quarter in their study and two, three and five in ours. Their data start in 2001 and ours in 2010, which gives them about 70 quarters before the test period, against at most 19 training quarters for our networks. The inputs of their network are six lags of the target, the components of the HICP, unit labour costs and world demand, while ours are inflation and energy inflation. The benchmarks in their study are ARIMA, a naive forecast, a neural network and gradient boosting. The working paper defines the naive forecast as the last observed value in its methods section but calls it seasonal in its conclusion. No benchmark is described as using seasonal price changes, and in our data the model with the lowest MAE uses them at every horizon. We have not run their model on our sample.

Pesaran et al. (2009), Dées and Güntner (2017) and Cepni and Clements (2024) find that foreign information improves inflation forecasts. Our Clark-West tests and the relative errors point weakly in the same direction. In Pesaran et al. (2009) the gain is limited to short horizons, as it is in our global VAR, whose error with links is lower at $h = 1$ only.

## 6.3 Limitations

1.  The test period was known when every design in this paper was written, and parts of the analysis were added after seeing earlier results (Section 4.7).
2.  There are 32 to 35 origins and one inflation surge. The confidence intervals are wide, and average errors depend heavily on eight origins. With the surge in the sample, comparisons of forecasts rarely or never find a simulated spillover (Section 5.5).
3.  The networks are small and are trained on 16 to 53 quarters. Larger networks, longer samples or richer inputs could give other results.
4.  The import shares leave out the United Kingdom and all other countries outside the EU, and trade data combine two Eurostat releases.
5.  Quarterly averages may miss spillovers that take place within a few months. The simulated spillover has the form of the network autoregression and covers $h = 1$ only, and the simulated countries all respond alike to common shocks.
6.  The data are revised releases. A forecaster at the time would have seen slightly different numbers.
7.  The global VAR has two variables per country and no oil price. Published versions are larger.
8.  The study measures forecast accuracy. It does not identify causes of inflation.

## 6.4 Next steps

The main need is data that played no part in this work. Eurostat has HICP and bilateral trade for the years before 2010. We have not looked at these values. They allow one test of one hypothesis, for example that import-weighted partner inflation adds to equal-weighted partner inflation in explaining differences between countries, with the design registered before the data are opened. Monthly data would suit this test better than quarterly data. A draft of such a test is in the repository. In planning it we estimated the effect on monthly data from 2010 to 2025, which is where the hypothesis comes from, so only the earlier years can test it.

# 7. Conclusion

Adding trade links did not significantly lower the inflation forecast errors of any of 15 model versions for the 27 EU countries, and in most comparisons the average error was higher. Links increased the error in the common level of inflation, most of all in the GCN during the 2022 to 2023 surge. They slightly reduced the errors in the differences between countries, but equal weights did this at least as well as import shares. A seasonal autoregression without links had a lower error than every network, though not significantly.

This does not show that trade links carry no information. In simulated panels with the same surge, the comparison with no links did not detect even a strong spillover. In-sample regressions with more power give positive but imprecise estimates, and they were chosen or added after seeing these data.

A study that reports a gain from an economic network should show that the gain remains against equal weights, on the part of the error that differs between countries. If it reports no gain, it should show that its tests could have found one.

# Data and code availability

All-items, energy and core prices come from the Eurostat HICP database, and bilateral trade from Eurostat Comext. The code, protocols, data and result files are at <https://github.com/mrayanasim09/MarketEquationDiscovery> (release v2.3.0). The benchmark comes from commit `e2d697c`, the other training settings, regressions, tuned networks and VAR models from `2cbafec`, the anchored networks, the network autoregression and the simulation from `fa460ae`, and Tables 8 and 9 from `519e1dd`.

This paper replaces a working paper on SSRN (<https://doi.org/10.2139/ssrn.7009041>) that covered 23 economies with different data and advised central banks to track the structure of trade networks. The results here give no support for that advice. Earlier drafts of the present study contained errors, which are listed in the repository's change log.

# Declarations

**Conflict of interest:** none. **Funding:** none.

# Appendix A: Results for all graphs

The two benchmark networks were also run with five further graphs. `export_share` weights partners by their share in a country's exports, `undirected` by exports plus imports, `log_trade` by the log of imports, and `top_k_incoming` keeps the five largest suppliers. `degree_preserving_random` shuffles the import values among pairs of countries, again in every quarter and with a new draw for each seed.

**Table A1: MAE of the benchmark networks by graph**

<!-- table A1 -->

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

<!-- end table A1 -->

*Notes: `identity_no_trade` has no links and `uniform` has equal weights. The lowest value in each column is in bold.*

**Table A2: Change in MAE against no links**

<!-- table A2 -->

| Graph | GCN h=1 | GCN h=2 | GCN h=4 | Temporal h=1 | Temporal h=2 | Temporal h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `import_share` | +0.428 (0.42) | +0.646 (0.42) | +0.554 (0.42) | +0.016 (0.59) | +0.037 (0.42) | +0.100 (0.42) |
| `export_share` | +0.414 (0.42) | +0.623 (0.42) | +0.530 (0.42) | +0.018 (0.52) | +0.036 (0.42) | +0.104 (0.42) |
| `undirected` | +0.422 (0.42) | +0.633 (0.42) | +0.537 (0.42) | +0.016 (0.59) | +0.037 (0.42) | +0.101 (0.42) |
| `log_trade` | +0.419 (0.42) | +0.624 (0.42) | +0.510 (0.42) | +0.033 (0.42) | +0.059 (0.39) | +0.136 (0.33) |
| `top_k_incoming` | +0.449 (0.42) | +0.663 (0.42) | +0.542 (0.42) | +0.018 (0.55) | +0.036 (0.42) | +0.087 (0.42) |
| `degree_preserving_random` | +0.411 (0.42) | +0.602 (0.42) | +0.456 (0.42) | +0.040 (0.33) | +0.063 (0.35) | +0.125 (0.33) |
| `uniform` | +0.416 (0.42) | +0.617 (0.42) | +0.494 (0.42) | +0.036 (0.39) | +0.062 (0.39) | +0.137 (0.33) |

<!-- end table A2 -->

*Notes: P-values in brackets, adjusted over 78 tests (Tables A2 and A3 together), with fixed-smoothing critical values. Bold: below 0.05.*

![Change in MAE against the same network without links, for each graph, with 95% confidence intervals. The two rows use different scales.](paper/figures/graph_differences.png){#fig:graph_differences width=95%}

**Table A3: Change in MAE against equal weights**

<!-- table A3 -->

| Graph | GCN h=1 | GCN h=2 | GCN h=4 | Temporal h=1 | Temporal h=2 | Temporal h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `import_share` | +0.012 (0.77) | +0.028 (0.66) | +0.060 (0.60) | -0.019 (0.11) | **-0.024 (0.02)** | -0.037 (0.39) |
| `export_share` | -0.001 (0.93) | +0.006 (0.82) | +0.036 (0.64) | **-0.018 (0.02)** | **-0.025 (0.02)** | -0.033 (0.42) |
| `undirected` | +0.007 (0.82) | +0.016 (0.75) | +0.043 (0.62) | -0.019 (0.06) | **-0.025 (0.02)** | -0.036 (0.39) |
| `log_trade` | +0.003 (0.62) | +0.007 (0.58) | +0.016 (0.46) | -0.002 (0.24) | -0.003 (0.17) | -0.002 (0.55) |
| `top_k_incoming` | +0.033 (0.60) | +0.045 (0.62) | +0.048 (0.66) | -0.018 (0.33) | -0.026 (0.16) | -0.050 (0.39) |
| `degree_preserving_random` | -0.005 (0.82) | -0.015 (0.62) | -0.038 (0.42) | +0.004 (0.39) | +0.001 (0.87) | -0.012 (0.42) |

<!-- end table A3 -->

*Notes: As Table A2.*

**Table A4: Linear regressions, MAE without links and change with import shares**

<!-- table A4 -->

| Linear model | No links h=1 | No links h=2 | No links h=4 | Links h=1 | Links h=2 | Links h=4 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Pooled, 1 lag | 1.969 | 2.815 | 3.317 | +0.120 (0.35) | +0.265 (0.29) | +0.361 (0.19) |
| Pooled, 1 lag, energy | 1.995 | 2.886 | 3.470 | +0.081 (0.37) | +0.345 (0.20) | +1.183 (0.15) |
| Pooled, 2 lags | 1.633 | 2.435 | 3.211 | +0.094 (0.43) | +0.283 (0.26) | +0.544 (0.23) |
| Pooled, 2 lags, energy | 1.609 | 2.370 | 3.289 | -0.103 (0.54) | -0.088 (0.71) | +1.020 (0.24) |
| Country intercepts, 1 lag | 1.989 | 2.837 | 3.297 | +0.093 (0.44) | +0.218 (0.36) | +0.343 (0.25) |
| Country intercepts, 1 lag, energy | 2.004 | 2.886 | 3.421 | +0.056 (0.49) | +0.314 (0.20) | +1.142 (0.15) |
| Country intercepts, 2 lags | 1.628 | 2.422 | 3.281 | +0.075 (0.53) | +0.263 (0.29) | +0.456 (0.27) |
| Country intercepts, 2 lags, energy | 1.608 | 2.373 | 3.325 | -0.105 (0.55) | -0.092 (0.71) | +1.045 (0.23) |
| By country, 1 lag | 2.061 | 2.945 | 3.646 | +0.080 (0.30) | +0.257 (0.19) | +0.370 (0.19) |
| By country, 1 lag, energy | 2.126 | 3.163 | 4.128 | +0.073 (0.45) | +0.275 (0.05) | +1.097 (0.09) |
| By country, 2 lags | 1.738 | 2.617 | 3.890 | +0.055 (0.44) | +0.209 (0.12) | +0.152 (0.35) |
| By country, 2 lags, energy | 1.907 | 2.909 | 4.562 | +0.043 (0.86) | +0.239 (0.51) | +1.204 (0.22) |

<!-- end table A4 -->

*Notes: Unadjusted p-values in brackets, with fixed-smoothing critical values.*

# Appendix B: Model settings

| Model | Settings |
|:-----------|:---------------------------------------|
| Constant 2% | 2% for every country and quarter |
| Seasonal mean | Known price changes, then the country's average change for the season over all earlier years |
| Persistence | Last observed inflation rate |
| ARIMA | AR($p$) with a constant, $p \le 4$ chosen by AIC, no differencing |
| ETS | Additive errors, no trend, no seasonality |
| VAR, Shrinkage VAR | One lag of inflation in 27 countries; ridge penalty 0 and 1.0, unpenalised constant |
| Dynamic Factor | One factor with one lag, standardised series |
| Minnesota BVAR | Four lags of inflation in 27 countries, random-walk prior mean; tightness chosen at every origin from 30 values between 0.01 and 2 |
| Global VAR | One lag of inflation and energy inflation, current and lagged foreign averages, the same kind of prior in each country model |
| Ridge | Penalty 1.0, standardised inputs |
| Gradient Boosting | 100 iterations, learning rate 0.05, L2 penalty 1.0 |
| MLP, LSTM, TCN | One hidden layer; one LSTM layer; two convolutions of width 2. The LSTM and TCN see four quarters |
| Benchmark networks | Hidden size 16, 30 full-batch steps of Adam, learning rate 0.01, 20 seeds, also for the MLP, LSTM and TCN |
| Tuned networks | 10, 30, 100 or 300 steps, hidden size 4 or 16, raw or standardised target; lowest MAE on the last four training origins, three seeds |
| Anchored networks | As the benchmark networks, with a standardised target, weight decay 0.01 and 5, 10, 20, 40 or 80 steps; lowest MAE on the last eight training origins, 20 seeds |

A first version of the global VAR used least squares. It was unstable at origins before the test period, with single errors of up to 56 points, and was replaced before any test-period forecast was made. If a classical model cannot be fitted, the code uses persistence and records it. This did not happen in the reported runs.

# References

Angelopoulos, G., Bragoudakis, Z., Dimitriou, D., and Tsioutsios, A. (2026). A new proposal for forecasting inflation in the Eurozone: A global model. *Journal of Forecasting*, 45(5), 2393--2425. Working-paper version: Bank of Greece Working Paper 350, <https://doi.org/10.52903/wp2025350>.

Atkeson, A., and Ohanian, L. E. (2001). Are Phillips curves useful for forecasting inflation? *Federal Reserve Bank of Minneapolis Quarterly Review*, 25(1), 2--11.

Auer, R. A., Levchenko, A. A., and Sauré, P. (2019). International inflation spillovers through input linkages. *Review of Economics and Statistics*, 101(3), 507--521.

Bańbura, M., Giannone, D., and Reichlin, L. (2010). Large Bayesian vector autoregressions. *Journal of Applied Econometrics*, 25(1), 71--92.

Benjamini, Y., and Hochberg, Y. (1995). Controlling the false discovery rate: A practical and powerful approach to multiple testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289--300.

Campagne, E., Amara-Ouali, Y., Goude, Y., Zehavi, I., and Kalogeratos, A. (2026). A diagnostic protocol for GNNs in electricity load forecasting: Separating parameter sharing from neighborhood access. *arXiv preprint* arXiv:2610.35074.

Cepni, O., and Clements, M. P. (2024). How local is the local inflation factor? Evidence from emerging European countries. *International Journal of Forecasting*, 40(1), 160--183.

Ciccarelli, M., and Mojon, B. (2010). Global inflation. *Review of Economics and Statistics*, 92(3), 524--535.

Clark, T. E., and West, K. D. (2007). Approximately normal tests for equal predictive accuracy in nested models. *Journal of Econometrics*, 138(1), 291--311.

Coroneo, L., and Iacone, F. (2020). Comparing predictive accuracy in small samples using fixed-smoothing asymptotics. *Journal of Applied Econometrics*, 35(4), 391--409.

Crespo Cuaresma, J., Feldkircher, M., and Huber, F. (2016). Forecasting with global vector autoregressive models: A Bayesian approach. *Journal of Applied Econometrics*, 31(7), 1371--1391.

Dées, S., and Güntner, J. (2017). Forecasting inflation across euro area countries and sectors: A panel VAR approach. *Journal of Forecasting*, 36(4), 431--453.

Dewachter, H., Houssa, R., and Toffano, P. (2012). Spatial propagation of macroeconomic shocks in Europe. *Review of World Economics*, 148(2), 377--402.

Diebold, F. X., and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business and Economic Statistics*, 13(3), 253--263.

Faust, J., and Wright, J. H. (2013). Forecasting inflation. In G. Elliott and A. Timmermann (Eds.), *Handbook of Economic Forecasting* (Vol. 2, pp. 2--56). Elsevier.

Giannone, D., Lenza, M., and Primiceri, G. E. (2015). Prior selection for vector autoregressions. *Review of Economics and Statistics*, 97(2), 436--451.

Goulet Coulombe, P., Leroux, M., Stevanovic, D., and Surprenant, S. (2022). How is machine learning useful for macroeconomic forecasting? *Journal of Applied Econometrics*, 37(5), 920--964.

Hewamalage, H., Bergmeir, C., and Bandara, K. (2021). Recurrent neural networks for time series forecasting: Current status and future directions. *International Journal of Forecasting*, 37(1), 388--427.

Kabukçuoğlu, A., and Martínez-García, E. (2018). Inflation as a global phenomenon: Some implications for inflation modeling and forecasting. *Journal of Economic Dynamics and Control*, 87, 46--73.

Kipf, T. N., and Welling, M. (2017). Semi-supervised classification with graph convolutional networks. *International Conference on Learning Representations*.

Kirschstein, N., and Sun, Y. (2024). The merit of river network topology for neural flood forecasting. *Proceedings of the 41st International Conference on Machine Learning*, PMLR 235, 24713--24725.

Knight, M., Leeming, K., Nason, G., and Nunes, M. (2020). Generalized network autoregressive processes and the GNAR package. *Journal of Statistical Software*, 96(5), 1--36.

Li, Y., Yu, R., Shahabi, C., and Liu, Y. (2018). Diffusion convolutional recurrent neural network: Data-driven traffic forecasting. *International Conference on Learning Representations*.

Litterman, R. B. (1986). Forecasting with Bayesian vector autoregressions: Five years of experience. *Journal of Business and Economic Statistics*, 4(1), 25--38.

Makridakis, S., Spiliotis, E., and Assimakopoulos, V. (2018). Statistical and machine learning forecasting methods: Concerns and ways forward. *PLOS ONE*, 13(3), e0194889.

Martin, F., and Crespo Cuaresma, J. (2017). Weighting schemes in global VAR modelling: A forecasting exercise. *Letters in Spatial and Resource Sciences*, 10(1), 45--56.

Medeiros, M. C., Schütte, E. C. M., and Soussi, T. S. (2026). Global inflation forecasting. *International Journal of Forecasting*, in press. <https://doi.org/10.1016/j.ijforecast.2026.09.003>

Medeiros, M. C., Vasconcelos, G. F. R., Veiga, Á., and Zilberman, E. (2021). Forecasting inflation in a data-rich environment: The benefits of machine learning methods. *Journal of Business and Economic Statistics*, 39(1), 98--119.

Nason, G. P., and Palasciano, H. A. (2026). Forecasting UK consumer price inflation with RaGNAR: Random generalised network autoregressive processes. *International Journal of Forecasting*, 42(1), 181--202.

Nason, G. P., and Wei, J. L. (2022). Quantifying the economic response to COVID-19 mitigations and death rates via forecasting purchasing managers' indices using generalised network autoregressive models with exogenous variables. *Journal of the Royal Statistical Society Series A*, 185(4), 1778--1792.

Pesaran, M. H., Schuermann, T., and Smith, L. V. (2009). Forecasting economic and financial variables with global VARs. *International Journal of Forecasting*, 25(4), 642--675.

Pesaran, M. H., Schuermann, T., and Weiner, S. M. (2004). Modeling regional interdependencies using a global error-correcting macroeconometric model. *Journal of Business and Economic Statistics*, 22(2), 129--162.

Stark, T., and Croushore, D. (2002). Forecasting with a real-time data set for macroeconomists. *Journal of Macroeconomics*, 24(4), 507--531.

Stock, J. H., and Watson, M. W. (2007). Why has US inflation become harder to forecast? *Journal of Money, Credit and Banking*, 39(s1), 3--33.

Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., and Bengio, Y. (2018). Graph attention networks. *International Conference on Learning Representations*.

Wu, Z., Pan, S., Chen, F., Long, G., Zhang, C., and Yu, P. S. (2021). A comprehensive survey on graph neural networks. *IEEE Transactions on Neural Networks and Learning Systems*, 32(1), 4--24.
