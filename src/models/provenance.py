"""Record which commit, configuration and data produced a result."""
from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path

from src.acquisition.common import sha256
from src.config import ROOT


def git_commit() -> str:
    result = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def build_execution_provenance(config_path: Path, data_files: list[Path]) -> dict[str, str]:
    """One record shared by every row of a run. Call it before the run, while HEAD is the code that runs."""
    config_hash = sha256(config_path)
    timestamp = datetime.now(timezone.utc).isoformat()
    commit = git_commit()
    run_id = f"v2-{commit[:12]}-{config_hash[:12]}-{timestamp.replace(':', '').replace('+00:00', 'Z')}"
    return {
        "run_id": run_id,
        "git_commit": commit,
        "dataset_version": " ".join(f"{path.name}:sha256:{sha256(path)}" for path in data_files),
        "configuration_id": f"sha256:{config_hash}",
        "execution_timestamp": timestamp,
    }
