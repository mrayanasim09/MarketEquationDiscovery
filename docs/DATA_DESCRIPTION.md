# Data

The panel covers all 27 EU countries: AUT, BEL, BGR, CYP, CZE, DEU, DNK, ESP, EST, FIN, FRA, GRC, HRV, HUN, IRL, ITA, LTU, LUX, LVA, MLT, NLD, POL, PRT, ROU, SVK, SVN and SWE.

## Sources

| Source | Series |
|---|---|
| Eurostat HICP | Monthly index for all items (CP00) and for electricity, gas and other fuels (CP045); core prices without energy and food for the monthly estimates in Section 5.6 only |
| Eurostat Comext | Monthly bilateral goods exports in euros |

Both are revised data, not the figures available at each forecast date. Trade among the first 20 countries in alphabetical order comes from the July 2026 Comext release, and trade with ESP, POL, PRT, ROU, SVK, SVN and SWE from the December 2026 release.

## Processing

1. Monthly values are aggregated to quarters: averages for prices, sums for trade.
2. Inflation is the year-over-year percentage change of the quarterly index.
3. Trade is stored as `A[exporter, importer]` in euros, one matrix per quarter.

Inputs are standardised with means and standard deviations from the training rows only.

## Model inputs

- MLP, ridge and gradient boosting use five values: inflation, energy inflation, inflation volatility over four quarters, total exports and total imports.
- LSTM, TCN, GCN and Temporal Graph use inflation and energy inflation.
- The time-series models use inflation only, and the constant 2% forecast uses no data.
