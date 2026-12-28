# Statistical tests

The code is in `src/models/evaluate_benchmark_engine_v2_1.py`.

- **Comparison:** each GNN, graph, seed and horizon is compared with seven models: ARIMA, ETS, dynamic factor, ridge, gradient boosting, LSTM and TCN. Persistence, the MLP, the VAR and the BVAR are not tested.
- **Loss:** absolute error, averaged over countries at each forecast origin.
- **Test:** Diebold-Mariano with the Harvey-Leybourne-Newbold small-sample correction and Bartlett weights with h-1 lags.
- **Confidence interval:** moving-block bootstrap with blocks of four quarters and 2,000 draws.
- **Multiple tests:** Benjamini-Hochberg at 5%, within each combination of GNN, graph and horizon (140 tests).

## Reading `dm_tests.parquet`

- `loss_difference` is the GNN's error minus the comparator's. Negative means the GNN is better.
- Use `p_value_bh`, not `p_value`.
- Seeds share the same data. Agreement across seeds measures sensitivity to initial weights and does not add evidence.
- The trade graphs are not tested against the identity graph.
