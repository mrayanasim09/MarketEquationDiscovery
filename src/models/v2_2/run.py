"""Run the corrected benchmark: python -m src.models.v2_2.run

Fits every model at every calibration and test origin, then writes forecasts,
metrics, tests and a manifest. Files are written only after everything succeeds.
"""
from __future__ import annotations

import argparse
import logging
import multiprocessing
import os
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats

from src.models.results import BENCHMARK, Run
from src.models.scoring import score_forecasts
from src.models.v2_2.config import CONFIG
from src.models.v2_2.evaluate import paired_tests
from src.models.v2_2.forecasters import forecast
from src.models.v2_2.panel import Panel, load_panel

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
    torch.set_num_threads(1)  # one process per core; also keeps results independent of the worker count
    logging.basicConfig(level=logging.WARNING)


def over_origins(function: Callable, jobs: list[tuple], workers: int, run: Run) -> list[pd.DataFrame]:
    """function(job) for every job, in order, over several processes."""
    os.environ["OMP_NUM_THREADS"] = "1"  # read by scikit-learn when the workers start
    frames = []
    with multiprocessing.get_context("spawn").Pool(workers, _start_worker) as pool:
        for frame in pool.imap(function, jobs):
            frames.append(frame)
            print(f"{len(frames)}/{len(jobs)} done, {run.minutes()} min", flush=True)
    return frames


def require_complete(forecasts: pd.DataFrame, expected: int) -> None:
    if len(forecasts) != expected or not np.isfinite(forecasts[["mean", "actual"]]).all().all():
        raise RuntimeError(f"expected {expected} finite forecasts, got {len(forecasts)} rows")


def _run_origin(job: tuple[int, int, list[int]]) -> pd.DataFrame:
    (horizon, t, seeds), panel = job, load_panel()
    frames = []
    for name, seed, variant in _runs(seeds):
        mean, fallback = forecast(name, panel, horizon, t, seed=seed, variant=variant)
        frames.append(pd.DataFrame({
            "country": panel.countries, "forecast_origin": panel.quarters[t], "target_quarter": panel.quarters[t + horizon],
            "horizon": horizon, "model": name, "graph_variant": variant, "seed": "deterministic" if seed is None else str(seed),
            "mean": mean, "actual": panel.cpi[t + horizon], "fallback": fallback,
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trial", type=Path, metavar="FOLDER", help="use two seeds and write to FOLDER; skips the commit check")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run = Run(args.trial or BENCHMARK, trial=bool(args.trial))
    seeds, panel = CONFIG["seeds"][:2] if args.trial else CONFIG["seeds"], load_panel()
    calibration_jobs, test_jobs = calibration_tasks(panel), task_list(panel)
    frames = over_origins(_run_origin, [(h, t, seeds) for h, t in calibration_jobs + test_jobs], args.workers, run)
    calibration = pd.concat(frames[:len(calibration_jobs)], ignore_index=True)
    forecasts = pd.concat(frames[len(calibration_jobs):], ignore_index=True)
    require_complete(forecasts, len(test_jobs) * len(_runs(seeds)) * len(panel.countries))

    scales = interval_scales(calibration)
    forecasts = add_intervals(forecasts, scales)
    run.save(
        {"calibration_forecasts": calibration, "forecasts": forecasts, "metrics": score_forecasts(forecasts), "tests": paired_tests(forecasts)},
        seeds=seeds, interval_scales=scales.reset_index(name="scale").to_dict("records"),
        fallback_share=forecasts.groupby("model")["fallback"].mean().loc[lambda share: share > 0].to_dict(),
    )


if __name__ == "__main__":
    main()
