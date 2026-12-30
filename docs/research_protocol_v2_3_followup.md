# Protocol v2.3 follow-up: checks made after a critical review

Written on 2026-12-30, before the runs below. It adds to [protocol v2.3](research_protocol_v2_3.md) and its [extensions](research_protocol_v2_3_extensions.md), and changes none of their forecasts.

**These checks are post hoc.** They answer objections from a simulated journal review of the draft. The reviewer had tried rough versions of several of them on the same test period, and their results were known when this was written:

- Removing the error shared by all countries leaves the GCN with links 3% better than without links and 4 to 5% worse than equal weights. Neither is significant.
- The Clark-West test gives p-values of 0.03 to 0.13 for the global VAR, with nearly the same values for equal weights.
- An AR(1) on seasonally adjusted price changes has a lower error than the seasonal mean at h = 1 and 2.
- Networks trained for 30 steps on the deviation from the seasonal mean do better at h = 1 and worse later. Links do not help them.
- In six simulated panels the Temporal Graph model missed most of a strong spillover.

Not known: any result from the attention network, early stopping, the network autoregression with links, or the simulation described here.

## 1. New models

Same data, origins and information cutoff as v2.3. Each runs with `import_share`, `uniform` and `identity_no_trade`.

- **Seasonal network autoregression.** Quarterly log price changes minus the country's average for that season. Each country has its own AR(1) coefficient, and one coefficient, common to all countries, multiplies the weighted average of the other countries' last value. Least squares, iterated forward, then added up to a year-over-year rate. This is a GNAR(1,[1]) model. Without links it is a seasonal AR(1) for each country.
- **Anchored networks.** The networks predict the difference between inflation and the seasonal-mean forecast, so they start from the price changes already known at the origin. The target is standardised. Weight decay is 0.01, the learning rate 0.01, the hidden size 16. The number of steps (5, 10, 20, 40 or 80) has the lowest MAE on the last eight training origins, averaged over 20 seeds, in a network trained only on outcomes known before the first of them. The network is then trained again on all training origins.
- The anchored networks are the GCN, the Temporal Graph model and an **attention network**. It uses four quarters of both inputs. Its weights on other countries are a softmax of a learned score plus the log of the graph weight. With equal weights the network learns its links freely; with import shares it starts from trade.

## 2. Tests

Fixed-smoothing critical values (Coroneo and Iacone, 2020) are the main ones from here on, for p-values and intervals. The original p-values stay in the appendix.

- **Links, 24 tests:** `import_share` against no links and against equal weights, for the four new models at three horizons. Adjusted together with Benjamini-Hochberg.
- **Clark-West:** every model with links against the same model without, for `import_share` and `uniform`. One-sided, on seed-averaged forecasts and squared errors. Models: both v2.3 networks, both tuned networks, the global VAR, the 12 linear models and the four new models, so 126 tests, adjusted together. Shrinkage, early stopping and tuning make some of these pairs only approximately nested.
- **Common and relative error.** At each origin and seed, the mean error over countries is the common part and the rest is the relative part. The comparisons with no links and with equal weights are repeated on the relative part.

How they will be read:

1. **Links lower the realised error** if `import_share` has an adjusted p-value below 0.05 against no links and a lower error.
2. **Foreign inflation carries information** if a Clark-West test has an adjusted p-value below 0.05.
3. **Trade weights matter** only if `import_share` beats `uniform` with an adjusted p-value below 0.05.

These are three separate claims. Without significance the paper says that no evidence was found, not that there is no effect.

## 3. Positive control

Can these models find a spillover that is there? One hundred panels are simulated for each of six designs and passed through the same code as the real data.

- Seasonally adjusted price changes follow x(i,t) = 0.3 x(i,t-1) + b * sum over j of w(i,j,t-1) x(j,t-1) + u(t) + e(i,t). The weights w are the actual import shares. b is 0, 0.3 or 0.6.
- e is normal with standard deviation 0.55, close to the actual relative variation. In the calm designs the common shock u is normal with the standard deviation of the actual common innovations before 2021. In the surge designs u is set so that the average path equals the actual one, which includes 2021 to 2023.
- Actual seasonal averages are added, and prices and year-over-year rates are built from the sum. Energy inflation is an independent panel from the same process with b = 0.
- Horizon 1, the 35 test origins, two seeds, one refit a year to limit computing time.
- Models: both v2.3 networks, the three anchored networks and the seasonal network autoregression, which is the true model.

Reported: the average change in MAE from links, and how often links are significantly better than no links, and import shares than equal weights, at an unadjusted 5% level.

If a model rarely detects b = 0.6, its result on the actual data says little about spillovers, and the paper will say so.

## 4. Known limits

- Nothing here is a test on unseen data. Data from before 2010 stay unopened and are reserved for a separate test (`docs/superpowers/specs/2026-12-28-correct-then-retest-design.md`).
- The simulated spillover has the exact form of the network autoregression, which favours that model.

## 5. Added after the simulation

Written on 2026-12-30, after the results of section 3 and a rough version of the check below were known.

In the surge designs no model found a spillover against no links in any panel, whatever its size. The simulation had tested only the realised error. The paper also uses the Clark-West test and the relative part of the error, so the same 600 panels are now used to see how often those find the spillover. Only the seasonal network autoregression is run, because it made the panels and takes a minute.

Reported: how often each test is significant at the unadjusted 5% level, and the change in the relative error. With b = 0 every finding against equal weights and in the Clark-West test is a false alarm. A lower relative error against no links with b = 0 shows that this comparison alone is not evidence of a spillover.

## 6. Added after the second review

Written on 2026-12-30, before the full run of `src/models/v2_2/power.py` and after the reviewer's rough versions of every item below were known. Section 5 was first run with an own lag of 0.3 only (commit `0747b1e`); that folder is kept as `v2_3_power_first_run`, and this run replaces it.

Two corrections to the sections above:

- The Clark-West range of 0.03 to 0.13 quoted at the top covered several models. For the global VAR alone it is 0.09 to 0.13.
- Section 3 calls simulated energy inflation "an independent panel". Its country noise is independent, but in the surge designs it follows the same actual common path as inflation. The surge panels also share that path with each other, so they show one surge with 100 draws of country noise.

New checks:

- **Own lag.** The value 0.3 in section 3 was a judgement and not an estimate. Section 5 is repeated with 0.15 and 0.05. The networks are not run again.
- **Two more tests on the panels.** The MAE without the origins in 2022 and 2023, and the regression described next.
- **The spillover in the actual data.** Least squares of seasonally adjusted price changes on each country's own lag and the import-weighted partners' lag, with quarter effects and errors clustered by quarter. Quarter effects remove everything common to all countries, so only the trade pattern identifies the coefficient. Samples: all quarters, before 2021, without 2021Q3 to 2023Q4, and without the Baltic countries as importers. The placebo relabels the trade partners at random 2,000 times. This is in-sample and exploratory.
- **No network.** An AR(1) for the average price change of the 27 countries and one per country for its deviation from it. If this gives the lower relative error that links give, links are not needed for it.
- **Energy.** The GCN with and without import shares on 100 surge panels without a spillover, once with energy that follows the surge and once with calm energy. Also on the actual data with the simulation's two seeds and yearly training.

## 7. Added after the third review

Written on 2026-12-30, before the full run and after the values below were known, except the power of the placebo, which the reviewer had measured with a rough version. The run of section 6 (commit `670146f`) is kept as `v2_3_power_second_run`.

- **Monthly estimates.** Section 6 estimated the spillover on quarterly data only. A monthly regression for the same years already existed in `src/retest`, where it was used to plan the reserved test, and its result differs: it is larger before 2021 than after and passes its placebo test. The paper now reports it. It has 23 countries (without the Baltic countries and Romania), own inflation at five lags, distance-weighted foreign inflation, month effects and country-by-calendar-month effects. It was chosen after many tries on these data. The version with all 27 countries is new.
- **The surge.** One regression with separate coefficients inside and outside 2021Q3 to 2023Q4, to test whether they differ.
- **Intervals** of 95% for every estimate.
- **The placebo in simulated panels,** with 99 relabellings per panel and an own lag of 0.3.

After a fourth review, also on 2026-12-30:

- **The placebo is the same in every row.** The quarterly regression counted t-statistics on both sides, and the monthly one counted coefficients on one side, so the two could not be compared. Both now use the two-sided t-statistic. The one-sided version is saved as well and stays the rule of the reserved test. With it the monthly p-values are lower (for example 0.004 instead of 0.07 for 2011 to 2020).
- **No claim about timing.** The estimates before and after 2021 have wide intervals, and no difference between periods is significant in either regression. In one monthly regression with a coefficient per period, the order is even reversed (0.19 to 2020, 0.28 from 2021, t = 0.8). The paper says that the estimates are too imprecise to show a change.
- The core price index for 2010 to 2025, which the monthly regression reads, is now in the repository. The third run (commit `4eade3e`) is kept as `v2_3_power_third_run`.
