# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

- Section 6.2 of the paper: the comparison with Angelopoulos et al. (2026) now says that the targets and forecast distances differ, and describes their benchmarks more exactly. It also no longer says that our networks do not beat ARIMA: some have a lower error, though not significantly.

## [2.3.0] - 2026-12-30
### Added
- Protocol v2.3 and trade data for all 27 EU countries. The first 20 had been cut off alphabetically.
- A seasonal mean forecast as a benchmark model and comparator.
- A Minnesota BVAR, a global VAR and networks tuned on past data only (`src/models/v2_2/extensions.py`), with their protocol. The paper compares them with and without links.
- One module for paired forecast tests (`src/models/v2_2/evaluate.py`), which now saves fixed-smoothing p-values, and one for saved runs (`src/models/results.py`), which checks file hashes and refuses runs made with other data.
- The manifests of the runs behind the paper are in the repo.
- Corrected benchmark in `src/models/v2_2`. The 20-country run (v2.2) is from commit `5c5be77` and the 27-country run (v2.3) from `e2d697c`.
- The paper reports the v2.3 results, with new tables, figures and conclusions. `src/models/paper_figures.py` replaces `generate_v2_1_manuscript.py`.
- `src/models/paper_tables.py`, which writes the paper's tables from the result files, and `paper/build.py`, which builds the LaTeX, PDF and Word copies.
- Tests for the graphs, data transformation, paper tables and corrected benchmark. GitHub Actions now runs them.
- Checks asked for by a critical review (`src/models/v2_2/followup.py`): a seasonal network autoregression, networks that start from the seasonal forecast, an attention network, Clark-West tests, a split of the error into common and country-specific parts, and 600 simulated panels (`--simulate`). `src/models/v2_2/power.py` counts how often each test finds the spillover, estimates it in the actual panel, and forecasts with the EU average in place of a network.
- `src/models/paper_facts.py`, which prints the numbers that the paper quotes outside its tables.
- `src/retest`: a draft of the test on 1999-2009 data and a simulation of how often it would detect an effect. Neither has used that data.

### Fixed
- The retest download asked for 322 of the 702 country pairs and no all-items prices. Trade between the other 20 countries would have counted as zero.
- The robustness files record the commit and data behind them, and an old file is no longer reused silently.
- A mistyped release date is refused before the download. It used to leave a file that blocked the next attempt.
- `requirements.txt` pins the pandas version that produced the results (3.0.3).
- `graph_manifest.json` no longer contains paths on the author's computer, and a failed LaTeX build prints its error.
- The country list stops with an error if a country has inflation or trade data but not both. It used to drop the country silently.
- The Diebold-Mariano variance divides autocovariances by n, the standard formula.
- Trade graphs keep each country's own inflation. In the saved v2.1 results, six of the seven gave it almost no weight.
- Table 6 of the paper reported 7, 4 and 3 of 20 seeds beating ARIMA. The result file says 0 in each case.
- The BVAR tuning record, which came from no run, was replaced with a real validation.
- The paper and docs no longer describe a Minnesota prior, attention layers or tuning that the code does not have.
- Data ingestion runs again: `src/validate_v2_inputs.py`, deleted in 0f11c14, is restored without its check of processed files.
- A second download no longer overwrites an archived file, and a month that is already in the raw tables is refused.
- Random graphs in v2.2 are independent between seeds.
- v2.2 results record the commit at the start of the run and the hashes of the files it reads.
- `reproduce.sh` and `reproduce.ps1` run v2.2 and require Python 3.12.

- The dynamic factor model is fitted to the end. It stopped after 50 steps at every origin of the reported run. An unfinished time-series fit now counts as a failed fit.
- A quarter with fewer than three months of trade data gets no graph, and a run stops at the start if the last quarter lacks inflation.
- The retest refuses a country without imports, duplicate or missing trade months, and origins without a full year of history.
- New raw and processed data files are no longer ignored by git.
- `paper/build.py` takes the PDF's author details from `manuscript.md`.

### Changed
- The paper is shorter and built around the split of the error. Its tests and intervals use fixed-smoothing critical values. It no longer reports prediction intervals.

### Removed
- `methods_appendix.md`, whose settings are now in the paper's Appendix B, and trial files of the first engine in `experiments/results/v2`.
- The query address repeated on every row of the raw tables, which made the trade table 92 MB. It is in `raw_manifest.json`. The files that the models read did not change.
- Exact copies of the cover letter, LaTeX file, PDF and reproducibility guide, a trade edge table that no code read, and the second download script.
- `create_splits.py`, `transform/validate.py` and the four files they wrote, which the benchmark never read; `analyze_v2_1_results.py`; the bootstrap intervals; `environment.yml` and `seaborn`.
- Four citations that could not be found in Crossref or by web search.
- The old v2 engine, scripts that patched the paper by hand, the unused IMF and Comtrade scripts, and `networkx`.
- The v2.1 engine, its tuning, validators and report script. Their last version is in commit `9deb0a6`.
- Both `response_to_reviewers.md` files. They answered an AI review of an earlier draft.
- Five planning documents for designs that were never used or were replaced.

### Errors in earlier drafts

The paper reports the v2.3 runs. Earlier drafts reported two other runs.

The first (v2.1) had the following errors:


- In six of seven trade graphs, a country's own inputs had almost no weight, because a self-loop of 1 was added to trade values in euros. Own and partner inputs now have separate parameters.
- Most graphs weighted export destinations although the argument is about import costs. All trade graphs except `export_share` and `undirected` now use imports.
- The learned models trained on one more quarter of inflation than the time-series models, and the GCN on three more origins than the other learned models. All models now have the same cutoff, and all learned models the same origins.
- The ridge model, the VAR with shrinkage and the dynamic factor model had no constant. The dynamic factor model failed at some origins and was replaced by persistence without a record.
- The interval widths were partly set with outcomes from 2017, inside the test period, and were the same at every horizon.
- Trade graphs were not tested against the control graph, and each of 20 seeds was tested separately. One draft reported seeds with significant wins over ARIMA; there were none.
- Drafts described a Minnesota prior, an attention mechanism and tuning that the code did not contain.
- Four references that could not be verified were removed, and the authors of Kawamoto et al. (2018) were corrected.

The second (v2.2) corrected these errors but had three problems of its own:

- It covered only the first 20 EU members in alphabetical order. Import shares left out the other seven members, which supply about a fifth of the 20 countries' imports from the EU.
- The dynamic factor model stopped after 50 fitting steps, before it had converged. In that draft it had the lowest MAE at $h = 4$. Fully fitted on the same 20 countries, it does not.
- Trade weights beat equal weights significantly in four comparisons. The result was not robust to other training settings, which that draft did not report.

## [2.1.0] - 2026-07-20
### Added
- V2.1 Journal Benchmark implementation.
- 20 random seeds per neural model.
- Evaluation using 8 different graph structure variants.
- Support for probabilistic forecasting metrics (e.g., CRPS).
- Moving-block bootstrap Diebold-Mariano tests for statistical significance in the presence of serial correlation.

## [2.0.0] - 2026-07-18
### Added
- V2 Benchmark Engine architecture.
- Transactional storage of result files.
- More models in the model registry.

## [1.0.0] - 2026-06-27
### Added
- Initial v1 study release (archived).
- Data ingestion pipelines for CEPII BACI.
- Baseline forecasting for 23 countries.
