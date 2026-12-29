# Protocol v2.3: all 27 EU countries

This protocol was written on 2026-12-29, before any forecast error for the 27-country panel was computed. It changes only what is listed here. Everything else follows [protocol v2.2](research_protocol_v2_2.md).

It is not a fresh test. The test period, 2017Q1 to 2025Q3, is the same, and the results for 20 of the 27 countries were known when this was written.

## Why

The 20 countries in v2.2 were the first 20 EU members in alphabetical order, because the first trade download stopped there. Import shares also left out the seven missing suppliers, whose median share of the 20 countries' EU imports is 21%.

## What changes

| v2.2 | v2.3 |
|---|---|
| 20 countries | All 27: Poland, Portugal, Romania, Slovakia, Slovenia, Spain and Sweden are added |
| The factor model stopped after 50 steps, before its fit had finished | Up to 1,000 steps for the factor model, ARIMA and ETS. A fit that does not finish counts as failed |
| No seasonal forecast | A seasonal mean: known price changes, then each country's average change for that season over all earlier years. It is also a comparator in the secondary tests |
| Autocovariances in the Diebold-Mariano variance divided by n-k | Divided by n, the standard formula |
| Bootstrap intervals | Intervals from the standard error of the Diebold-Mariano test |

The networks keep their v2.2 training: 30 steps on the unscaled target. That setting was not chosen for its results, and changing it now would be a choice made after seeing them.

Trade between the first 20 countries comes from Eurostat's release of 2026-07-16, and trade with the seven added countries from the release of 2026-12-16.

## Tests

- **Primary, 78 tests:** each GNN on each graph against no links and against equal weights, at each horizon.
- **Secondary, 432 tests:** each GNN on each graph against nine other models.

P-values are adjusted with Benjamini-Hochberg at 5% within each family. All tests are reported.

## How the results will be read

1. **Trade links help** if a trade graph has a lower error than no links, with an adjusted p-value below 0.05.
2. **Trade weights matter** if a trade graph has a lower error than equal weights, with an adjusted p-value below 0.05.
3. Either finding is called robust only if the adjusted p-value is also below 0.05 under fixed-smoothing critical values (Coroneo and Iacone, 2020), and the difference keeps its sign for `import_share` in all three checks below. Otherwise the paper reports it as not robust.
4. If neither holds, the paper says there is no evidence that trade links help. It gives the confidence intervals and does not claim that links have no effect.

## Checks, reported whatever they show

- Both networks retrained with a scaled target, with 100 steps, and with both, for `import_share`, no links and equal weights.
- Twelve linear models with and without partner inflation.
- Two other versions of the seasonal mean: the last five years only, and scaled to 2% a year.
- The difference between `import_share` and no links, separately for the seven added countries and the other 20.

## Known limits

- The first-order VAR has 28 coefficients per country and fewer than 28 quarters to fit them at the first test origins, so its early forecasts are close to interpolation. It is reported but not tested.
- A two-seed trial checks that the code runs. Only its completeness and failed fits are read, not its errors.

## Running it

```bash
.venv/bin/python -m src.models.v2_2.run          # writes experiments/results/v2_3/
.venv/bin/python -m src.models.v2_2.robustness   # writes experiments/results/v2_3_robustness/
```

The code stays in `src/models/v2_2`. The 20-country results in `experiments/results/v2_2/` are not touched.
