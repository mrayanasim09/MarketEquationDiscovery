# Code architecture

All commands run from the repo root as `python -m src.<module>`.

| Folder | What it does |
|---|---|
| `src/acquisition/` | Downloads Eurostat HICP and Comext data and records where each file came from |
| `src/ingestion/` | Parses the downloads into monthly tables in `data/raw/v2/` |
| `src/transform/` | Builds quarterly features, and trade matrices in `data/processed/v2/` |
| `src/models/` | Models, benchmark, evaluation, tables and figures |

The raw and processed data are in the repo, so the benchmark needs no download. To add data: download it with `src.acquisition.download`, run the ingestion script, then `src.acquisition.build_manifest`, `src.validate_v2_inputs` and the scripts in `src/transform/`. A month that is already in the raw tables is refused, whichever release it comes from.

## Main files in `src/models/`

- `v2_2/` is the benchmark: `config.json` holds every setting, `graphs.py` builds the graphs, `forecasters.py` the models, `evaluate.py` runs the tests, and `run.py` runs it all.
- `neural.py` and `training.py` hold the neural models without a graph and their training loop.
- `scoring.py` computes the error measures. `v2_2/evaluate.py` holds everything about comparing two forecasts: losses, both kinds of p-value, intervals and the adjustment for many tests.
- `results.py` knows where each saved run is, writes it with its commit and data hashes, and checks both when it is read.
- `paper_tables.py` writes the result tables into the paper. `paper_figures.py` draws the figures into `paper/figures/`. Both read the v2.3 results.
- `extensions.py` in `v2_2/` holds the Minnesota BVAR, the global VAR and the tuned networks, and writes to `experiments/results/v2_3_extensions/`.
- `robustness.py` in `v2_2/` runs the first checks made after the main run. `followup.py` holds the network autoregression, the anchored networks and the simulated panels (`--simulate`). `power.py` counts how often each test finds the simulated spillover and estimates it in the actual panel.
- `paper_facts.py` prints the numbers that the paper quotes outside its tables.

The v2.1 engine, its tuning and its validators were removed. Their last version is in commit `9deb0a6`.

## Writing results

The benchmark, the robustness checks, the extensions, the follow-up models, the simulation and the power checks each write to a folder of their own under `experiments/results/`, and only after every forecast has succeeded. A run stops at the start if its folder already holds results or if `src/` or `data/processed/` has uncommitted changes. Each file records the commit, the configuration hash and the hashes of the data files. The `manifest.json` files are in the repo, so a downloaded result file can be checked.
