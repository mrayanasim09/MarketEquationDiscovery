# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
### Added
- Corrected benchmark in `src/models/v2_2`. The full run has not been done.
- `src/models/paper_tables.py`, which writes the paper's tables from the result files, and `paper/build.py`, which builds the LaTeX, PDF and Word copies.
- Tests for the graphs, data transformation, paper tables and corrected benchmark. GitHub Actions now runs them.

### Fixed
- Trade graphs keep each country's own inflation. In the saved v2.1 results, six of the seven gave it almost no weight.
- Table 6 of the paper reported 7, 4 and 3 of 20 seeds beating ARIMA. The result file says 0 in each case.
- The BVAR tuning record, which came from no run, was replaced with a real validation.
- The paper and docs no longer describe a Minnesota prior, attention layers or tuning that the code does not have.

### Removed
- Four citations that could not be found in Crossref or by web search.
- The old v2 engine, scripts that patched the paper by hand, the unused IMF and Comtrade scripts, and `networkx`.

## [2.1.0] - 2026-07-20
### Added
- V2.1 Journal Benchmark implementation.
- Prospective test configuration with 20 distinct random seeds for robustness.
- Evaluation using 8 different graph structure variants.
- Support for probabilistic forecasting metrics (e.g., CRPS).
- Moving-block bootstrap Diebold-Mariano tests for statistical significance in the presence of serial correlation.

## [2.0.0] - 2026-07-18
### Added
- V2 Benchmark Engine architecture.
- Transactional storage mechanisms for reliable experimental artifact persistence.
- Expanded model registry to support additional baseline and experimental architectures.

## [1.0.0] - 2026-06-27
### Added
- Initial v1 study release (archived).
- Data ingestion pipelines for CEPII BACI.
- Baseline forecasting for 23 countries.
