"""Raw data must not be overwritten, and a month must come from one source only."""
from __future__ import annotations

import csv
import json
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from src import validate_v2_inputs
from src.acquisition import build_manifest, common, download
from src.ingestion import common as ingestion
from src.ingestion import eurostat_comext_ingest


def test_a_second_download_keeps_the_first_file(tmp_path, monkeypatch):
    response = SimpleNamespace(content=b"first", status_code=200, headers={}, raise_for_status=lambda: None)
    monkeypatch.setattr(common, "requests", SimpleNamespace(get=lambda *args, **kwargs: response))
    target = tmp_path / "source.json"
    common.download_raw(url="https://example.org/data", destination=target)
    response.content = b"second"
    with pytest.raises(FileExistsError):
        common.download_raw(url="https://example.org/data", destination=target)
    assert target.read_bytes() == b"first"


def test_a_mistyped_release_date_is_refused_before_the_download(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "FOLDERS", {"trade": tmp_path})
    monkeypatch.setattr(common, "requests", SimpleNamespace(get=lambda *args, **kwargs: pytest.fail("downloaded")))
    options = {"table": "trade", "url": "https://example.org", "dataset-name": "d", "coverage-description": "c", "release-lag-description": "l",
               "license-note": "n", "source-identifier": "a", "source-release-date": "30-12-2026"}
    monkeypatch.setattr(sys, "argv", ["download", *(f"--{name}={value}" for name, value in options.items())])
    with pytest.raises(SystemExit):
        download.main()
    assert not list(tmp_path.iterdir())


def _archive(folder, source_id: str) -> None:
    """One archived Comext reply: Germany to Austria, January and February 2020."""
    codes = {"freq": ["M"], "reporter": ["DE"], "partner": ["AT"], "product": ["TOTAL"], "flow": ["2"],
             "indicators": ["VALUE_IN_EUROS"], "time": ["2020-01", "2020-02"]}
    payload = folder / f"{source_id}.json"
    payload.write_text(json.dumps({
        "id": list(codes), "size": [len(c) for c in codes.values()], "value": {"0": 10.0, "1": 20.0},
        "dimension": {name: {"category": {"index": {code: i for i, code in enumerate(c)}}} for name, c in codes.items()},
    }))
    (folder / "records").mkdir(exist_ok=True)
    (folder / "records" / f"{source_id}.json").write_text(json.dumps({
        "source_identifier": source_id, "local_file": payload.name, "sha256": common.sha256(payload), "frequency": "monthly",
        "source_release_date": "2026-01-01", "source_url": "https://example.org", "retrieved_at": "2026-01-02",
    }))


def test_ingestion_reads_a_reply_once_and_refuses_an_overlapping_release(tmp_path, monkeypatch):
    table = tmp_path / "trade.csv"
    table.write_text(",".join(validate_v2_inputs.TRADE_COLUMNS) + "\n")
    monkeypatch.setattr(ingestion, "ROOT", tmp_path)
    monkeypatch.setattr(ingestion, "ACQUISITION_RECORDS_DIR", tmp_path / "records")
    monkeypatch.setattr(eurostat_comext_ingest, "ROOT", tmp_path)
    monkeypatch.setattr(eurostat_comext_ingest, "TRADE_FILE", table)
    for source_id in ("release_1", "release_2"):
        _archive(tmp_path, source_id)

    monkeypatch.setattr(sys, "argv", ["ingest", "--source-identifier", "release_1"])
    eurostat_comext_ingest.main()
    rows = list(csv.DictReader(table.open()))
    assert [(r["exporter"], r["importer"], r["observation_period"], r["trade_value"]) for r in rows] == [
        ("DEU", "AUT", "2020-01", "10.0"), ("DEU", "AUT", "2020-02", "20.0")]

    before = table.read_bytes()
    monkeypatch.setattr(sys, "argv", ["ingest", "--source-identifier", "release_2"])
    with pytest.raises(ValueError, match="duplicate"):
        eurostat_comext_ingest.main()
    assert table.read_bytes() == before


def test_validation_rejects_a_month_from_two_sources():
    row = dict.fromkeys(validate_v2_inputs.TRADE_COLUMNS, "x") | {
        "exporter": "DEU", "importer": "AUT", "observation_period": "2020-01", "trade_value": "1", "frequency": "monthly",
        "source_release_date": "2026-01-01", "retrieved_at": "2026-01-02",
        "observation_status": "observed", "missing_reason": "",
    }
    one = pd.DataFrame([row | {"source_identifier": "a"}])
    assert validate_v2_inputs.validate_trade(one) == []
    two = pd.concat([one, one.assign(source_identifier="b")], ignore_index=True)
    assert "1 duplicate" in validate_v2_inputs.validate_trade(two)[0]


def test_manifest_builder_imports():
    assert callable(build_manifest.main)
