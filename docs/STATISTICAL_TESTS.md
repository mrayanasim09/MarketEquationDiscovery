# Statistical tests

The tests are in `src/models/v2_2/evaluate.py`.

- **Loss:** absolute error, averaged over countries and seeds at each forecast origin.
- **Primary family (78 tests):** each GNN on each graph against the same GNN on `identity_no_trade` and on `uniform`.
- **Secondary family (384 tests):** each GNN on each graph against the constant 2% forecast, ARIMA, ETS, dynamic factor, ridge, gradient boosting, LSTM and TCN.
- **Test:** Diebold-Mariano with the Harvey-Leybourne-Newbold small-sample correction and Bartlett weights with h lags.
- **Confidence interval:** moving-block bootstrap with blocks of four quarters and 2,000 draws.
- **Multiple tests:** Benjamini-Hochberg at 5%, within each family.

## Reading `tests.parquet`

- `loss_difference` is the tested GNN's error minus the comparator's. Negative means the tested GNN is better.
- Use `p_value_bh`, not `p_value`.
- `ci_low` and `ci_high` are not adjusted for the number of tests.
