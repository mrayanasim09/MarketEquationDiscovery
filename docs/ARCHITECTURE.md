# Code architecture

All commands run from the repo root as `python -m src.<module>`.

| Folder | What it does |
|---|---|
| `src/acquisition/` | Downloads Eurostat HICP and Comext data and records where each file came from |
| `src/ingestion/` | Parses the downloads into monthly tables in `data/raw/v2/` |
| `src/transform/` | Builds quarterly features, trade matrices and forecast samples in `data/processed/v2/` |
| `src/models/` | Models, benchmark, evaluation, tables and figures |

The ingestion scripts cannot run at present: they import `src/validate_v2_inputs.py`, which was deleted in commit 0f11c14. The raw and processed data are in the repo, so the benchmark does not need them.

## Main files in `src/models/`

- `run_benchmark_engine_v2_1.py` fits every model at every test origin and writes the result files.
- `neural.py` defines the five neural models, and `baselines.py` the ridge-shrinkage VAR and gradient boosting.
- `graphs/factory.py` builds the eight graphs.
- `features.py` builds model inputs, and `training.py` selects training rows and fits the neural models.
- `tuning/` computes validation errors and prediction-interval widths. Each model has one candidate, so nothing is tuned.
- `evaluate_benchmark_engine_v2_1.py` computes error measures and significance tests.
- `paper_tables.py` writes the result tables into the paper. `generate_v2_1_manuscript.py` draws the figures.

## Writing results

The engine works in `experiments/results/v2_1/staging/` and moves its files to `experiments/results/v2_1/` when the run completes. It stops if result files already exist there.
