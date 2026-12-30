# Frequently asked questions

**Why 20 seeds?**
A neural network's error depends on its random starting weights. At h = 1 the GCN's error varies widely between seeds.

**Why do the networks without links have the lowest errors?**
The differences are not statistically significant. For the GCN they come almost entirely from the inflation peak in 2022 and 2023, when its forecasts were too high, and more so with links to other countries. See Section 5.3 of the paper.

**Does this show that inflation does not spread through trade?**
No. In simulated panels that follow the actual path of common inflation, a comparison with no links never finds a spillover, even a strong one. In-sample regressions have more power. Their estimates of the spillover are positive but imprecise, and the regressions were chosen or added after seeing these data. See Sections 5.5 and 5.6 of the paper.

**I see convergence warnings. Is something broken?**
No. ARIMA fits four lag lengths and drops any that did not finish. If no fit of a model finishes, the benchmark uses the persistence forecast and marks the row in the `fallback` column.

**How long does a full run take?**
It takes under an hour on an Apple Silicon laptop. The robustness checks and the added models are two more runs of similar length. The follow-up models take about 20 minutes and the simulated panels a few hours. For a quick test with two seeds, run `python -m src.models.v2_2.run --trial FOLDER`.

**Can I add a country?**
The country list, data and trade matrices would all have to be rebuilt.
