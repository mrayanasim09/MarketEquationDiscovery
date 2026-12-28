# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A research repo: a pseudo-out-of-sample benchmark asking whether bilateral trade networks help graph neural networks forecast quarterly inflation in 20 EU countries, plus the paper built from it (`paper/manuscript.md`).

## Commands

Run everything from the repo root with the project venv. Modules import as `src.…`, so use `-m`.

```bash
# All tests, then one test (install pytest first; it is not in requirements.txt)
.venv/bin/python -m pytest
.venv/bin/python -m pytest tests/test_v2_2.py::test_top_k_keeps_the_largest_suppliers

# Lint exactly as CI does
ruff check src tests paper --select=E,F,W,I --ignore=E501,E701,E702

# Rebuild from existing parquet files: analysis, figures, tables in the paper, then tex/pdf/docx
.venv/bin/python -m src.models.analyze_v2_1_results
.venv/bin/python -m src.models.generate_v2_1_manuscript
.venv/bin/python -m src.models.paper_tables          # --check compares without writing
.venv/bin/python paper/build.py                      # needs pandoc and xelatex

# Corrected benchmark: a two-seed trial, then the real run (needs committed src/ and data/processed/)
.venv/bin/python -m src.models.v2_2.run --trial /tmp/v2_2_trial
.venv/bin/python -m src.models.v2_2.run
```

Edit only `paper/manuscript.md`; `paper/build.py` overwrites every other copy of the paper. Text between `<!-- table N -->` markers is generated.

`reproduce.sh` installs the packages (Python 3.12 or newer) and runs v2.2. The run refuses to start while `experiments/results/v2_2/` holds results.

## Pipeline

`src/acquisition` → `src/ingestion` → `data/raw/v2` → `src/validate_v2_inputs.py` → `src/transform` → `data/processed/v2` → `src/models/v2_2` → `experiments/results/v2_2`. The paper still reads the saved v2.1 results through `paper_tables.py` and the figure and analysis scripts.

- `data/raw/v2` is hash-gated: `require_validated_raw()` fails if a raw CSV changes after validation. Raw HICP and Comext data are monthly; `src/transform` aggregates them to quarters.
- `forecast_samples.csv` stacks horizons 1, 2 and 4, so each country-origin can appear up to three times. Do not count its rows as observations.
- `src/models/v2_2` is the corrected benchmark (`docs/research_protocol_v2_2.md`), with one config file, `config.json`. The v2.1 engine was removed; its last version is in commit `9deb0a6`.
- The result parquet files are gitignored and exist only locally. Never overwrite them without asking.

## Conventions that are easy to get wrong

- Adjacency is `A[exporter, importer]` in raw euros. Models compute `adj @ x`, so row `i` must hold the weights that node `i` puts on its sources. Import shares need a transpose.
- At origin `t`, inputs stop at `t-1`, so "h=1" is two steps beyond the last observed CPI.
- `loss_difference` in `dm_tests.parquet` is graph minus comparator: negative means the graph model is better.

## Known problems (found December 2026)

The saved results in `experiments/results/v2_1`, and the paper's numbers, contain these defects. v2.2 fixes them. Its first full run (2026-12-29, commit `9deb0a6`) is in `experiments/results/v2_2`, but it predates the random-graph seeding fix, and the paper does not use it yet:

- They predate the self-loop fix: most trade graphs drop the country's own signal, and current code does not reproduce them.
- Learned models get one more quarter of CPI than the classical models.
- Ridge, the BVAR and the dynamic factor model have no constant. The "BVAR" is a ridge VAR, not a Minnesota prior.
- Interval widths use validation outcomes up to 2017Q4, inside the test period.

Also:

- `research_protocol.md` and `research_protocol_v2.md` in `docs/` are historical. Both copies of `response_to_reviewers.md` describe an earlier version of the paper.

Paper numbers must come from the parquet files.
