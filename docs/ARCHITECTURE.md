# Code architecture

All commands run from the repo root as `python -m src.<module>`.

| Folder | What it does |
|---|---|
| `src/acquisition/` | Downloads Eurostat HICP and Comext data and records where each file came from |
| `src/ingestion/` | Parses the downloads into monthly tables in `data/raw/v2/` |
| `src/transform/` | Builds quarterly features, trade matrices and forecast samples in `data/processed/v2/` |
| `src/models/` | Models, benchmark, evaluation, tables and figures |

The raw and processed data are in the repo, so the benchmark needs no download. To add data: download it, run the ingestion script, then `src.acquisition.build_manifest`, `src.validate_v2_inputs` and the scripts in `src/transform/`. A month that is already in the raw tables is refused, whichever release it comes from.

## Main files in `src/models/`

- `v2_2/` is the benchmark: `config.json` holds every setting, `graphs.py` builds the graphs, `forecasters.py` the models, `evaluate.py` runs the tests, and `run.py` runs it all.
- `neural.py` and `training.py` hold the neural models without a graph and their training loop.
- `evaluate_benchmark_engine_v2_1.py` computes error measures and the parts of the significance tests.
- `paper_tables.py` writes the result tables into the paper. `paper_figures.py` draws the figures into `paper/figures/`. Both read the v2.2 results.
- `analyze_v2_1_results.py` summarises the saved results of the old v2.1 run, which the paper no longer uses.

The v2.1 engine, its tuning and its validators were removed. Their last version is in commit `9deb0a6`.

## Writing results

`v2_2/run.py` writes to `experiments/results/v2_2/` only after every forecast has succeeded. It stops if results already exist there. Each file records the commit, the configuration hash and the hashes of the data files it read.
