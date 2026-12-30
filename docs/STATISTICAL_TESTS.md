# Statistical tests

The tests are in `src/models/v2_2/evaluate.py`.

- **Loss:** absolute error, averaged over countries and seeds at each forecast origin.
- **Primary family (78 tests):** each GNN on each graph against the same GNN on `identity_no_trade` and on `uniform`.
- **Secondary family (432 tests):** each GNN on each graph against the constant 2% forecast, the seasonal mean, ARIMA, ETS, dynamic factor, ridge, gradient boosting, LSTM and TCN.
- **Links family (18 tests):** import shares against no links and against equal weights, for the global VAR and both tuned networks.
- **Rivals family (96 tests):** each untuned GNN on each graph against the Minnesota BVAR and against the global VAR with import shares.
- **Follow-up family (24 tests):** import shares against no links and against equal weights, for the three anchored networks and the network autoregression.
- **Clark-West (126 tests):** every model with links against the same model without, one-sided, on squared errors.
- **Simulated panels:** unadjusted tests at 5%, to see how often each test finds a spillover that was built in.
- **In-sample regression:** price changes on own lags and import-weighted partners' lags, with quarter effects, errors clustered by quarter and a placebo that relabels the partners. It is in `src/models/v2_2/power.py`.
- **Test in the paper:** Diebold-Mariano with fixed-smoothing critical values (Coroneo and Iacone, 2020), for p-values and 95% confidence intervals.
- **Original test:** Diebold-Mariano with the Harvey-Leybourne-Newbold correction and Bartlett weights with h lags. The result files hold both.
- **Multiple tests:** Benjamini-Hochberg at 5%, within each family.

## Reading `tests.parquet`

- `loss_difference` is the tested GNN's error minus the comparator's. Negative means the tested GNN is better.
- The paper uses `p_value_fixed_bh`. The v2.3 benchmark file lacks that column, and `src.models.paper_tables` computes it from the forecasts. `p_value_bh` belongs to the original test.
