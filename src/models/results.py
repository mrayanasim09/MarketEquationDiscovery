"""Saved runs: where each is kept, how a finished run is written and how it is read back.

A run records the commit, the configuration and the data behind it. Reading checks the files against
the run's manifest, and refuses a run made with other data than the benchmark.
"""
from __future__ import annotations

import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import pandas as pd

from src.acquisition.common import sha256
from src.config import ROOT
from src.models.v2_2.config import CONFIG, CONFIG_PATH
from src.models.v2_2.panel import DATA_FILES

BENCHMARK = ROOT / "experiments/results/v2_3"
ROBUSTNESS = ROOT / "experiments/results/v2_3_robustness"
EXTENSIONS = ROOT / "experiments/results/v2_3_extensions"
FOLLOWUP = ROOT / "experiments/results/v2_3_followup"
SIMULATION = ROOT / "experiments/results/v2_3_simulation"
POWER = ROOT / "experiments/results/v2_3_power"
FORECAST_COLUMNS = ["model", "graph_variant", "seed", "horizon", "forecast_origin", "country", "mean", "actual"]
PACKAGES = ("numpy", "pandas", "scipy", "statsmodels", "scikit-learn", "torch")


def _git(*command: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *command], check=True, capture_output=True, text=True).stdout.strip()


def _manifest(folder: Path) -> dict:
    return json.loads((folder / "manifest.json").read_text())


class Run:
    """Create it before the first forecast, while HEAD is the code that runs, and save at the end."""

    def __init__(self, folder: Path, trial: bool = False, design: tuple[str, ...] = ()):
        if any(folder.glob("*.parquet")):
            sys.exit(f"{folder} already holds results; move them first")
        if not trial and (changes := _git("status", "--porcelain", "--", "src", "data/processed", *design)):
            sys.exit(f"commit these files first, so the recorded commit holds the code that ran:\n{changes}")
        self.folder, self.started = folder, time.time()
        commit, config_hash, timestamp = _git("rev-parse", "HEAD"), sha256(CONFIG_PATH), datetime.now(timezone.utc).isoformat()
        self.provenance = {
            "run_id": f"v2-{commit[:12]}-{config_hash[:12]}-{timestamp.replace(':', '').replace('+00:00', 'Z')}",
            "git_commit": commit,
            "dataset_version": " ".join(f"{path.name}:sha256:{sha256(path)}" for path in DATA_FILES),
            "configuration_id": f"sha256:{config_hash}",
            "execution_timestamp": timestamp,
        }

    def minutes(self) -> float:
        return round((time.time() - self.started) / 60, 1)

    def save(self, tables: dict[str, pd.DataFrame], **notes) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            table.assign(**self.provenance).to_parquet(self.folder / f"{name}.parquet", index=False)
        manifest = {
            **self.provenance, "config": CONFIG, "minutes": self.minutes(), **notes,
            "output_sha256": {name: sha256(self.folder / f"{name}.parquet") for name in tables},
            "python": sys.version, "platform": platform.platform(), "packages": {name: version(name) for name in PACKAGES},
        }
        (self.folder / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        print(f"wrote {self.folder} in {self.minutes()} min")


def load(folder: Path, name: str, columns: list[str] | None = None) -> pd.DataFrame:
    manifest, path = _manifest(folder), folder / f"{name}.parquet"
    if sha256(path) != manifest["output_sha256"][name]:
        raise ValueError(f"{path} is not the file its run wrote")
    if manifest["dataset_version"] != _manifest(BENCHMARK)["dataset_version"]:
        raise ValueError(f"{folder} was made with other data than the benchmark; run it again")
    return pd.read_parquet(path, columns=columns)
