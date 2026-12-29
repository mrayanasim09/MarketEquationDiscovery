# Statistical tests

The tests are in `src/models/v2_2/evaluate.py`.

- **Loss:** absolute error, averaged over countries and seeds at each forecast origin.
- **Primary family (78 tests):** each GNN on each graph against the same GNN on `identity_no_trade` and on `uniform`.
- **Secondary family (432 tests):** each GNN on each graph against the constant 2% forecast, the seasonal mean, ARIMA, ETS, dynamic factor, ridge, gradient boosting, LSTM and TCN.
- **Test:** Diebold-Mariano with the Harvey-Leybourne-Newbold small-sample correction and Bartlett weights with h lags.
- **Confidence interval:** 95%, from the standard error of the Diebold-Mariano test with a t distribution.
- **Second check:** p-values with fixed-smoothing critical values (Coroneo and Iacone, 2020).
- **Multiple tests:** Benjamini-Hochberg at 5%, within each family.

## Reading `tests.parquet`

- `loss_difference` is the tested GNN's error minus the comparator's. Negative means the tested GNN is better.
- Use `p_value_bh`, not `p_value`. The v2.3 benchmark file has no fixed-smoothing p-values; `src.models.robustness_report` computes them. Later runs save them as `p_value_fixed` and `p_value_fixed_bh`.
