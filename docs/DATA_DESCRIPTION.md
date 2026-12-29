# Data

The panel covers 20 EU countries: AUT, BEL, BGR, CYP, CZE, DEU, DNK, EST, FIN, FRA, GRC, HRV, HUN, IRL, ITA, LTU, LUX, LVA, MLT and NLD.

## Sources

| Source | Series |
|---|---|
| Eurostat HICP | Monthly index for all items (CP00) and for electricity, gas and other fuels (CP045) |
| Eurostat Comext | Monthly bilateral goods exports in euros |

Both are revised data, not the figures available at each forecast date.

## Processing

1. Monthly values are aggregated to quarters: averages for prices, sums for trade.
2. Inflation is the year-over-year percentage change of the quarterly index.
3. Trade is stored as `A[exporter, importer]` in euros, one matrix per quarter.
4. `forecast_samples.csv` stacks horizons 1, 2 and 4. A country and origin can appear three times, so do not count its rows as observations.

Inputs are standardised with means and standard deviations from the training rows only.

## Model inputs

- MLP, ridge and gradient boosting use five values: inflation, energy inflation, inflation volatility over four quarters, total exports and total imports.
- LSTM, TCN, GCN and Temporal Graph use inflation and energy inflation.
- The time-series models use inflation only, and the constant 2% forecast uses no data.
