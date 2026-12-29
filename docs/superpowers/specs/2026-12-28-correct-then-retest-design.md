# Correct the benchmark, then retest trade spillovers on unseen data

Status, 2026-12-29: the author approved the direction and asked to continue with Stage A. The paper, clean-up and v2.2 code are done, but the full v2.2 run is not. `docs/research_protocol_v2_2.md` records the final Stage A design, including changes from this document. Stage B has not started.

`docs/research_protocol_v2_1.md` stays unchanged as the record of what was run for v2.1.

## Intent

The current paper reports that trade networks do not help graph models forecast inflation. That result comes mostly from a bug that deletes each country's own past inflation from most trade graphs. The paper is public (SSRN 7009041 and GitHub), so the record needs correcting.

Exploratory work on the same data found a possible link: when a country's trade partners have high inflation, its own inflation is higher one month later. It was found after trying many versions, so it is a hypothesis. Monthly data from before 2010 has not been examined and can test it.

The two stages run in order:

- **Stage A** corrects the benchmark, the paper and the repository.
- **Stage B** freezes one test publicly, then runs it once on 1999-2009 data.

## Goals

- Every number in the paper is generated from a results file.
- The trade-versus-no-trade comparison answers the question the paper asks.
- The spillover test cannot be tuned after seeing its data.
- Every outcome of Stage B, including a null or inconclusive one, gets reported.

## Non-goals

- New model families, new covariates or a wider hyperparameter search.
- A claim that trade weights improve forecasts. The exploratory evidence does not support one.
- A causal claim about how inflation spreads.
- The methods paper about self-loops in other published work.

## What would make this a failure

- Looking at any 1999-2009 value before the test is frozen.
- Dropping a corrected result because it is less interesting.
- Overwriting the v2.1 results. They stay as the record of what was published.

## Approaches considered

| Approach | Trade-off |
|---|---|
| **Correct, then retest** (chosen by the author) | Fixes the record and gives a real chance at a stronger paper. Takes longest, and the retest may be inconclusive. |
| Only correct | Safest and fastest. Leaves a modest benchmark paper. |
| Methods paper on self-loop scaling | Only worth it if the bug overturns published conclusions elsewhere, which is unknown. |

## Stage A: correct the record

### A1. Graph models

- Give each country's own signal and its neighbours' signal separate weights: `relu(own(x) + adj @ neighbour(x))`, in both graph models. The no-trade control sets the neighbour term to zero. The control is then a special case of the trade model, so the comparison is fair.
- Remove self-loops from `graphs/factory.py`. Rows still sum to 1.
- `import_dependence` normalises in the wrong direction. Once corrected it is identical to `reversed` (checked on the 2025Q4 network). Keep one, named `import_share`.
- `log_trade`, `top_k_incoming` and `degree_preserving_random` have the same direction problem: each country's row holds its export destinations, not its import sources. Build them from the import side, so row `i` weights the countries that `i` buys from.
- Rename `directed_trade` to `export_share`, which is what the code computes. It becomes the only export-side graph.
- Add a `uniform` graph with equal weights on all other countries. It separates "neighbours help" from "trade weights help".
- The registry stays at eight: `import_share`, `export_share`, `undirected`, `log_trade`, `top_k_incoming`, `degree_preserving_random`, `uniform`, `identity_no_trade`.

### A2. Information cutoff

Training labels must satisfy `target_quarter < origin`, not `<=`. Learned and classical models then see the same last quarter of inflation.

### A3. Baselines

- Ridge gets an intercept.
- The "Minnesota BVAR" is a ridge-shrinkage VAR. Give it an intercept, rename it `shrinkage_var`, and describe it that way.
- VAR lag selection failed at all 35 origins tested, so fix the lag at 1 and delete the selection code.
- Add a constant 2% forecast.
- The factor model falls back to persistence without saying so in 14-16% of rows. Record every fallback and report the rate.

### A4. Tuning and intervals

- Run every model through the tuning script, including the shrinkage VAR. Its current record has round numbers and no validation runs behind it.
- Calibrate intervals separately for each horizon. The current 80% intervals cover about 52% of outcomes.

### A5. Statistical tests

- Average each model's loss across the 20 seeds first, then run one test per comparison. This replaces "x of 20 seeds" counts.
- Primary comparisons: each trade graph against `identity_no_trade` and against `uniform`. The paper currently tests neither.
- Secondary comparisons: graph models against the existing comparators plus the constant 2% forecast.
- Use HAC lag `h`, because forecasts reach `h + 1` quarters past the last observed inflation.
- Apply the false-discovery correction across each full family, as the protocol says.

### A6. Rerun

- Write to a new folder, `experiments/results/v2_2/`, with its own config and tuning record.
- Commit the code before the run, so the recorded commit contains the code that ran.
- Expected time: about 10 hours of computing in one process, plus tuning. The last run took 19.6 hours by the clock, but 10.3 of those were a single gap in the log. Running the three horizons in parallel should cut this. The new graph models have not been timed.

### A7. Paper and repository

- Build all tables from the parquet files. Delete `fix_md_tables.py`, `fix_counts.py`, `reconcile_prose_and_tables.py` and `rebuild_manuscript_tables.py`.
- Rewrite the claims to match the corrected results, whatever they are.
- Replace "prospective" and "pre-specified" with "pseudo-out-of-sample". Several model changes came after earlier test results were known.
- Correct the descriptions that do not match the code: feature count (2, not 4), "attention", top-5 rather than top-3, bootstrap draws, observations per country, the density-forecast statement, and data sources.
- Remove the four citations that could not be found, unless the author has copies: Bayoumi et al. 2023, Chen et al. 2023, Cheng et al. 2022, Wang et al. 2024.
- Use one ORCID iD everywhere.
- Fix the writing patterns listed in the audit.
- Add a short correction note saying what was wrong, what changed and how the results moved.

### A8. Code cleanup

- Resolve all 20 review findings. A finding in deleted code counts as resolved.
- Move the helpers still used from `run_benchmark_engine_v2.py` into the current engine, and delete the rest.
- Merge `tests/run_tests.py` into the pytest files, keeping any test that exists only there. Run the tests in CI.
- Delete the unused IMF and Comtrade scripts, and the unused `networkx` dependency.

### A9. Tests that must exist

Each must fail on today's code:

- Changing a country's own input changes its forecast under every graph.
- Zeroing the neighbour term reproduces the no-trade control exactly.
- `import_share` gives Austria's weight on Germany as Germany's share of Austria's imports.
- No training label is dated at or after the forecast origin.
- Ridge recovers a non-zero mean.
- Every model in the tuning record has validation runs.
- Every number in a generated table matches the parquet files.

## Stage B: the frozen test

### B1. Question

After accounting for a country's own recent inflation, does inflation in its import partners help explain its inflation one month later, beyond what geography explains?

### B2. Data

| Item | Coverage found, counts only |
|---|---|
| HICP all items, monthly | All 27 countries. 25 start in 1996-01, Bulgaria in 1996-12, Croatia in 1998-01. |
| Comext exports, monthly | 692 to 698 of 702 country pairs in the four sampled months, 1999-01 to 2008-06. |

Only the number of available cells was printed. No 1999-2009 value has been displayed or saved.

Trade weights use the previous four complete quarters, so forecast origins run from 2000-01 to 2009-11: 119 months.

### B3. Primary specification

- **Outcome:** month-on-month log change in HICP, one month ahead.
- **Regressor of interest:** import-share-weighted inflation of the other countries in the current month.
- **Controls:** own inflation at lags 0, 1, 2, 11 and 12; inverse-distance-weighted foreign inflation; month effects; country-by-calendar-month effects.
- **Countries:** the 27, less Estonia, Latvia and Lithuania, which drive much of the exploratory estimate. That leaves 24.
- **Inference:** a one-sided placebo test with 1,999 random relabellings of the trade network, plus a 90% interval from Driscoll-Kraay standard errors with 12 lags.

### B4. Decision rule

| Result | Condition | What it means |
|---|---|---|
| Supported | Placebo p < 0.05, interval above zero, estimate at least 0.15 | Write the spillover paper |
| No meaningful effect | Upper bound below 0.15 | Report the null |
| Inconclusive | Anything else | Report it as inconclusive, with no rescue specification |

The 0.15 cutoff is a judgement: roughly half the exploratory estimate. The author sets the final value before the freeze.

### B5. How well the test works

Simulated 200 times per case, with 119 months and 17 countries (the original 20 less the Baltics). The range covers two ways of generating data.

| True effect | Placebo test and t-test both pass |
|---|---|
| 0 (false alarm) | 1% to 7% |
| 0.15 | 11% to 36% |
| 0.30 | 54% to 82% |

These figures leave out the 0.15 minimum, so "Supported" will be rarer, especially when the true effect is near 0.15. When there is truly no effect, the test says so only 42% to 47% of the time. An inconclusive result is therefore a real possibility.

This is weaker than the sub-agent's earlier estimate of 58% at half the effect. Using 24 countries should help, but that has not been simulated.

### B6. Steps before the freeze

1. Search the literature on trade and inflation spillovers. Stop if the question is already answered.
2. Download 2010-2025 trade data for the seven missing countries. This period is already exploratory.
3. Re-estimate on 2010-2025 with all 27 countries, and repeat the simulation at 24.
4. If the chance of detecting a 0.30 effect is below 80%, bring that to the author before freezing.
5. Read Eurostat's notes on pre-2010 HICP method changes, such as the treatment of seasonal sales prices.
6. Write the test as one script. Check that it runs end to end on 2010-2025 data.

### B7. Freeze and run

1. Publish the script, this specification and the decision rule in a dated public commit. An OSF registration is better still, but the author has to create it.
2. Download the 1999-2009 data and record its hashes.
3. Run the script once. Report the output whatever it says.

If the script crashes on a data-format problem, fix only that, and publish the fix alongside the result.

### B8. Robustness checks, fixed in advance

These are reported next to the primary result and cannot change the decision:

- the Baltics included
- the original 20 countries, less the Baltics
- seasonal adjustment using only past data
- origins from 2002 on
- no distance control
- three months ahead
- one-month-ahead forecast errors for own-only, uniform and trade weights

## Constraints

- One laptop (10 cores, 16 GB of memory).
- `data/raw/v2` is hash-gated. New downloads go in a separate folder.
- Revised data only, so no real-time claim.
- Commits, pushes, SSRN uploads and registrations need the author's go-ahead.

## Decided by the author

- Correct first, then retest.

## Needed from the author

Answered on 2026-12-28:

1. **ORCID iD:** 0009-0005-7280-730X.
2. **The four citations:** the author has no copies, so they were removed.
3. **The BVAR tuning numbers:** an AI tool wrote them, with no run behind them. A real validation run replaced them.

## Left to the builder

File layout inside `src/models`, how the parallel run is split, and test structure.
