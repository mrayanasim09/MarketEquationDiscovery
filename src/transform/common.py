"""Shared guards and constants for the v2 transformation pipeline."""

from __future__ import annotations

import json

import pandas as pd

from src.acquisition.common import (
    MACRO_FILE,
    REGISTRY_FILE,
    TRADE_FILE,
    VALIDATION_MANIFEST_FILE,
    sha256,
)
from src.config import DATA_PROCESSED, ROOT

V2_PROCESSED = DATA_PROCESSED / "v2"
COUNTRIES_FILE = V2_PROCESSED / "countries.json"


def require_validated_raw() -> None:
    """Fail if raw inputs changed since their successful validation run."""
    if not VALIDATION_MANIFEST_FILE.is_file():
        raise FileNotFoundError(f"missing raw validation manifest: {VALIDATION_MANIFEST_FILE}")
    manifest = json.loads(VALIDATION_MANIFEST_FILE.read_text())
    expected = {path: manifest["raw_files"][str(path.relative_to(ROOT))]["sha256"] for path in (MACRO_FILE, TRADE_FILE, REGISTRY_FILE)}
    changed = [str(path.relative_to(ROOT)) for path, digest in expected.items() if not path.is_file() or sha256(path) != digest]
    if changed:
        raise RuntimeError(f"raw inputs differ from validation manifest; rerun raw validation before transformation: {changed}")


def ensure_output_dir() -> None:
    V2_PROCESSED.mkdir(parents=True, exist_ok=True)


def joined(values: pd.Series) -> str:
    return "|".join(sorted(set(values.astype(str))))
