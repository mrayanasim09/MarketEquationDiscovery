# Protocol v2.2: corrected benchmark

This protocol replaces v2.1 for new results. The v2.1 results stay in `experiments/results/v2_1/` as the record of what earlier drafts reported.

The test period is the same as in v2.1, and its results were known when these corrections were made. v2.2 therefore corrects the record. It is not a fresh test. A test on unseen data needs a separate protocol, fixed in advance.

A two-seed trial was run on 2026-12-29 to check the code. The errors of the non-graph models were read, but the comparisons between graphs were not.

**Amendment, 2026-12-29.** The random graphs were seeded with seed + quarter, so one seed reused the shuffles of the next seed from a neighbouring quarter. They are now seeded with the pair (seed, quarter). The error was found during the first full run, before any of its results were read. Only the `degree_preserving_random` forecasts change, and with them the tests on that graph and the adjusted p-values of its family.

## Question

Does a trade graph lower the error of a graph neural network, compared with the same network without neighbours and with equally weighted neighbours?

## What changed from v2.1

| v2.1 | v2.2 |
|---|---|
| Six of seven trade graphs gave a country's own inputs almost no weight | Own and neighbour inputs have separate weights. The no-trade control sets the neighbour term to zero |
| Most graphs weighted export destinations | Import weights, except `export_share` and `undirected` |
| `import_dependence` and `reversed` | One `import_share` graph |
| No equal-weight graph | `uniform` gives every other country the same weight |
| Learned models trained on outcomes up to quarter t | Outcomes up to quarter t-1, as for the classical models |
| The GCN trained on three more origins than the other learned models | All learned models use the same training origins |
| Ridge and BVAR had no intercept | Both have one, and the BVAR is named `shrinkage_var` |
| The factor model had no constant and could fail to start | It is fitted to standardised series, from a stationary starting value |
| VAR lag chosen by AIC, which failed | One lag |
| Failed fits became persistence forecasts without a record | Each one is flagged in the forecast file |
| One interval width per model, partly set with outcomes from 2017 | One width per model, graph and horizon, using only outcomes before 2017Q1 |
| 20 separate tests, one per seed | Losses are averaged over seeds, then tested once |
| Trade graphs were not tested against the control | They are the primary comparisons |

## Design

- **Data:** the committed files in `data/processed/v2/`.
- **Information at origin t:** data up to quarter t-1, for every model.
- **Target:** year-over-year inflation in quarter t+h, for h = 1, 2 and 4.
- **Test origins:** 2017Q1 to 2025Q3 (35, 34 and 32 by horizon).
- **Calibration origins:** 2015Q1 to 2016Q4, if the outcome falls before 2017Q1.
- **Models, graphs, seeds and parameters:** `src/models/v2_2/config.json`. Nothing is tuned.

## Tests

The loss is the absolute error, averaged over countries and seeds at each origin.

- **Primary, 78 tests:** each GNN on each graph against `identity_no_trade` and against `uniform`, at each horizon.
- **Secondary, 384 tests:** each GNN on each graph against eight other models, including the constant 2% forecast.

Each test is a Diebold-Mariano test with the Harvey-Leybourne-Newbold correction. The variance uses Bartlett weights with h lags, because the target is h+1 quarters after the last known figure. P-values are adjusted with Benjamini-Hochberg at 5%, separately for the primary and secondary families. Confidence intervals use a moving-block bootstrap with blocks of four quarters.

All results are reported, whatever they show.

**Result.** The reported run is from commit `5c5be77` (2026-12-29). Section 5 of the paper gives all 78 primary tests.

**Changes after the reported run (2026-12-29).** The dynamic factor model stopped after 50 steps, before its fit had finished, at every origin. The code now allows 1,000 steps and treats an unfinished ARIMA, ETS or factor fit as a failed fit. The bootstrap intervals were removed, because they were too narrow for these differences. The reported run predates both changes.

## Running it

```bash
.venv/bin/python -m src.models.v2_2.run
```

A full run takes under an hour on a laptop with four free cores. The command refuses to start if `src/` or `data/processed/` has uncommitted changes, or if results already exist. It writes `forecasts`, `calibration_forecasts`, `metrics` and `tests` as parquet files, plus `manifest.json`, to `experiments/results/v2_2/`.
