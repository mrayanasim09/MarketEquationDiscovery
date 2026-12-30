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
