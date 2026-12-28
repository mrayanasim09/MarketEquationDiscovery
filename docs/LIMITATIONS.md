# Limitations of the saved v2.1 results

`research_protocol_v2_2.md` lists how the corrected benchmark deals with most of these.

- **Graph error:** in six of the seven trade graphs of the saved run, a country's own inputs had almost no weight. The results do not measure the value of trade links.
- **Unequal information:** the learned models train on one more quarter of inflation than the classical models see.
- **Weak comparators:** the ridge model, the BVAR and the dynamic factor model have no constant, and the dynamic factor model fell back to persistence at five origins.
- **No tuning:** each model has one configuration.
- **Little data:** the first forecasts rest on 17 to 23 quarters.
- **One inflation surge:** the test period contains a single episode of high inflation.
- **Revised data:** the study does not use the data available at each forecast date.
- **Prediction intervals:** the 80% intervals of every model except the VAR contain far fewer than 80% of outcomes. Their widths use outcomes up to 2017Q4, which overlap the test period.
- **Scope:** 20 EU countries at quarterly frequency. The results concern forecast accuracy and do not identify causes of inflation.
