# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

A research repo: a pseudo-out-of-sample benchmark asking whether bilateral trade networks help graph neural networks forecast quarterly inflation in the EU countries, plus the paper built from it (`paper/manuscript.md`).

## Commands

Run everything from the repo root with the project venv. Modules import as `src.…`, so use `-m`.

```bash
# All tests, then one test (install pytest first; it is not in requirements.txt)
.venv/bin/python -m pytest
.venv/bin/python -m pytest tests/test_v2_2.py::test_top_k_keeps_the_largest_suppliers

# Lint exactly as CI does
ruff check src tests paper --select=E,F,W,I --ignore=E501,E701,E702

# Checks made after the main run, into experiments/results/v2_3_robustness; needs committed code
.venv/bin/python -m src.models.v2_2.robustness

# Minnesota BVAR, global VAR and tuned networks (docs/research_protocol_v2_3_extensions.md); needs committed code
.venv/bin/python -m src.models.v2_2.extensions

# Checks after the critical review (docs/research_protocol_v2_3_followup.md), then the simulated panels (hours); needs committed code
.venv/bin/python -m src.models.v2_2.followup
.venv/bin/python -m src.models.v2_2.followup --simulate
.venv/bin/python -m src.models.v2_2.power                 # power of the tests and the in-sample regression, minutes

# Numbers quoted in the paper's text
.venv/bin/python -m src.models.paper_facts

# Rebuild from the v2.3 parquet files: figures, tables in the paper, then tex/pdf/docx
.venv/bin/python -m src.models.paper_figures
.venv/bin/python -m src.models.paper_tables          # --check compares without writing
.venv/bin/python paper/build.py                      # needs pandoc and xelatex

# Benchmark: a two-seed trial, then the real run (needs committed src/ and data/processed/)
.venv/bin/python -m src.models.v2_2.run --trial /tmp/v2_2_trial
.venv/bin/python -m src.models.v2_2.run
```

Edit only `paper/manuscript.md`; `paper/build.py` overwrites every other copy of the paper. Text between `<!-- table N -->` markers is generated.

`reproduce.sh` installs the packages (Python 3.12 or newer) and runs the benchmark. The run refuses to start while `experiments/results/v2_3/` holds results.

## Pipeline

`src/acquisition` → `src/ingestion` → `data/raw/v2` → `src/validate_v2_inputs.py` → `src/transform` → `data/processed/v2` → `src/models/v2_2` → `experiments/results/v2_3`. `paper_tables.py` and `paper_figures.py` read those results into the paper.

- `data/raw/v2` is hash-gated: `require_validated_raw()` fails if a raw CSV changes after validation. Raw HICP and Comext data are monthly; `src/transform` aggregates them to quarters.
- `src/models/v2_2` is the benchmark, with one config file, `config.json`. The v2.1 engine was removed; its last version is in commit `9deb0a6`.
- The package keeps its name, but it now runs protocol v2.3 (`docs/research_protocol_v2_3.md`): all 27 EU countries.
- `src/models/results.py` writes and reads every saved run. `src/models/v2_2/evaluate.py` holds every forecast comparison; do not recompute a test elsewhere.
- The result parquet files are gitignored and exist only locally; their manifests are committed. Never overwrite them without asking.

## Conventions that are easy to get wrong

- Adjacency is `A[exporter, importer]` in raw euros. Models compute `adj @ x`, so row `i` must hold the weights that node `i` puts on its sources. Import shares need a transpose.
- At origin `t`, inputs stop at `t-1`, so "h=1" is two steps beyond the last observed CPI.
- `loss_difference` in `tests.parquet` is tested graph model minus comparator: negative means the tested model is better.

## Results on disk

- `experiments/results/v2_3`, `v2_3_robustness` and `v2_3_extensions` (BVAR, global VAR, tuned networks) are for the 27 countries. The table and figure scripts read them. The first comes from commit `e2d697c`, the other two from `2cbafec`. `v2_3_robustness_first_run` is an earlier run of the same checks, without a manifest.
- `v2_3_followup` (network autoregression, anchored networks) and `v2_3_simulation` (600 simulated panels) come from commit `fa460ae`; `v2_3_power` (power of the tests, in-sample regression, no-network autoregression) from `519e1dd`. The `v2_3_power_first_run`, `_second_run` and `_third_run` folders are earlier versions.
- `experiments/results/v2_2` is the 20-country run in the v2.2.0 release (commit `5c5be77`); the paper now reports v2_3 (commit `e2d697c`); `v2_2_robustness` holds its checks. `v2_2_first_run` predates the random-graph seeding fix.
- `experiments/results/v2_1` holds the old run, whose errors are listed in `CHANGELOG.md`. Its `manuscript/` folder is the old paper; nothing updates it.
- `research_protocol.md`, `research_protocol_v2.md` and `research_protocol_v2_1.md` in `docs/` are historical.

Paper numbers must come from the parquet files.
