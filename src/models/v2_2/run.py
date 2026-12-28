"""Run the corrected benchmark: python -m src.models.v2_2.run

Fits every model at every calibration and test origin, then writes forecasts,
metrics, tests and a manifest. Files are written only after everything succeeds.
"""
from __future__ import annotations

import argparse
import json
import logging
import multiprocessing
import os
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from src.acquisition.common import sha256
from src.config import ROOT
from src.models.evaluate_benchmark_engine_v2_1 import score_forecasts
from src.models.provenance import build_execution_provenance
from src.models.v2_2.config import CONFIG, CONFIG_PATH
from src.models.v2_2.evaluate import paired_tests
from src.models.v2_2.forecasters import forecast
from src.models.v2_2.panel import DATA_FILES, Panel, load_panel

RESULTS = ROOT / "experiments/results/v2_2"
KEYS = ["model", "graph_variant", "horizon"]


def _tasks(panel: Panel, first: str, last: str, target_before: int) -> list[tuple[int, int]]:
    return [
        (h, t) for h in CONFIG["horizons"] for t in range(panel.index(first), panel.index(last) + 1)
        if t + h < target_before
    ]


def calibration_tasks(panel: Panel) -> list[tuple[int, int]]:
    """Origins before the test period whose outcomes were also known before it."""
    return _tasks(panel, *CONFIG["calibration_origins"], target_before=panel.index(CONFIG["test_origins"][0]))


def task_list(panel: Panel) -> list[tuple[int, int]]:
    return _tasks(panel, *CONFIG["test_origins"], target_before=len(panel.quarters))


def _runs(seeds: list[int]) -> list[tuple[str, int | None, str]]:
    models = CONFIG["models"]
    return (
        [(name, None, "none") for name in models["classical"] + models["regression"]]
        + [(name, seed, "none") for name in models["neural"] for seed in seeds]
        + [(name, seed, variant) for name in models["graph"] for variant in CONFIG["graph_variants"] for seed in seeds]
    )


def _start_worker() -> None:
    global PANEL
    torch.set_num_threads(1)  # one process per core; also keeps results independent of the worker count
    logging.basicConfig(level=logging.WARNING)
    PANEL = load_panel()


def _run_origin(job: tuple[int, int, list[int]]) -> pd.DataFrame:
    horizon, t, seeds = job
    frames = []
    for name, seed, variant in _runs(seeds):
        mean, fallback = forecast(name, PANEL, horizon, t, seed=seed, variant=variant)
        frames.append(pd.DataFrame({
            "country": PANEL.countries, "forecast_origin": PANEL.quarters[t], "target_quarter": PANEL.quarters[t + horizon],
            "horizon": horizon, "model": name, "graph_variant": variant, "seed": "deterministic" if seed is None else str(seed),
            "mean": mean, "actual": PANEL.cpi[t + horizon], "fallback": fallback,
        }))
    return pd.concat(frames, ignore_index=True)


def interval_scales(calibration: pd.DataFrame) -> pd.Series:
    """Root mean square forecast error by model, graph and horizon."""
    squared = (calibration["actual"] - calibration["mean"]) ** 2
    return np.sqrt(squared.groupby([calibration[key] for key in KEYS]).mean())


def add_intervals(forecasts: pd.DataFrame, scales: pd.Series) -> pd.DataFrame:
    out = forecasts.join(scales.rename("scale"), on=KEYS)
    if not (np.isfinite(out["scale"]) & (out["scale"] > 0)).all():
        raise ValueError("a model has no usable interval scale")
    for level in (80, 95):
        width = stats.norm.ppf(0.5 + level / 200) * out["scale"]
        out[f"lower_{level}"], out[f"upper_{level}"] = out["mean"] - width, out["mean"] + width
    return out.drop(columns="scale")


def _uncommitted() -> str:
    command = ["git", "-C", str(ROOT), "status", "--porcelain", "--", "src", "data/processed"]
    return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", type=Path, metavar="FOLDER", help="use two seeds and write to FOLDER; skips the commit check")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    folder, seeds = (args.trial, CONFIG["seeds"][:2]) if args.trial else (RESULTS, CONFIG["seeds"])
    if (folder / "forecasts.parquet").exists():
        sys.exit(f"{folder} already holds results; move them first")
    if not args.trial and (changes := _uncommitted()):
        sys.exit(f"commit these files first, so the recorded commit holds the code that ran:\n{changes}")

    started = time.time()
    provenance = build_execution_provenance(CONFIG_PATH, DATA_FILES)
    panel = load_panel()
    calibration_jobs, test_jobs = calibration_tasks(panel), task_list(panel)
    frames = []
    os.environ["OMP_NUM_THREADS"] = "1"  # read by scikit-learn when the workers start
    with multiprocessing.get_context("spawn").Pool(args.workers, _start_worker) as pool:
        jobs = [(h, t, seeds) for h, t in calibration_jobs + test_jobs]
        for done, frame in enumerate(pool.imap(_run_origin, jobs), start=1):
            frames.append(frame)
            print(f"{done}/{len(jobs)} origins, {(time.time() - started) / 60:.1f} min", flush=True)

    calibration = pd.concat(frames[:len(calibration_jobs)], ignore_index=True)
    forecasts = pd.concat(frames[len(calibration_jobs):], ignore_index=True)
    expected = len(test_jobs) * len(_runs(seeds)) * len(panel.countries)
    if len(forecasts) != expected or not np.isfinite(forecasts[["mean", "actual"]]).all().all():
        raise RuntimeError(f"expected {expected} finite forecasts, got {len(forecasts)} rows")

    scales = interval_scales(calibration)
    forecasts = add_intervals(forecasts, scales).assign(**provenance)
    outputs = {
        "calibration_forecasts": calibration.assign(**provenance),
        "forecasts": forecasts,
        "metrics": score_forecasts(forecasts),
        "tests": paired_tests(forecasts).assign(**provenance),
    }
    folder.mkdir(parents=True, exist_ok=True)
    for name, frame in outputs.items():
        frame.to_parquet(folder / f"{name}.parquet", index=False)
    manifest = {
        **provenance, "config": CONFIG, "seeds": seeds, "minutes": round((time.time() - started) / 60, 1),
        "fallback_share": forecasts.groupby("model")["fallback"].mean().loc[lambda share: share > 0].to_dict(),
        "interval_scales": scales.reset_index(name="scale").to_dict("records"),
        "output_sha256": {name: sha256(folder / f"{name}.parquet") for name in outputs},
        "python": sys.version, "platform": platform.platform(),
        "packages": {name: version(name) for name in ("numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "torch")},
    }
    (folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"wrote {folder} in {manifest['minutes']} min")


if __name__ == "__main__":
    main()
