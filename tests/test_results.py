"""A saved run must name its data and code, and must not be mixed with other data or changed files."""
import json

import pandas as pd
import pytest

from src.acquisition.common import sha256
from src.models import results
from src.models.v2_2.panel import DATA_FILES


def test_a_run_records_its_data_and_reads_back(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "BENCHMARK", tmp_path / "main")
    for name in ("main", "extra"):
        results.Run(tmp_path / name, trial=True).save({"forecasts": pd.DataFrame({"mean": [1.0]})})
    manifest_file = tmp_path / "extra/manifest.json"
    manifest = json.loads(manifest_file.read_text())
    assert all(f"{path.name}:sha256:{sha256(path)}" in manifest["dataset_version"] for path in DATA_FILES)
    assert results.load(tmp_path / "extra", "forecasts").git_commit[0] == manifest["git_commit"]

    with pytest.raises(SystemExit, match="already holds results"):
        results.Run(tmp_path / "extra", trial=True)
    manifest_file.write_text(json.dumps(manifest | {"dataset_version": "older data"}))
    with pytest.raises(ValueError, match="other data"):
        results.load(tmp_path / "extra", "forecasts")
    pd.DataFrame({"mean": [2.0]}).to_parquet(tmp_path / "main/forecasts.parquet")
    with pytest.raises(ValueError, match="not the file"):
        results.load(tmp_path / "main", "forecasts")
