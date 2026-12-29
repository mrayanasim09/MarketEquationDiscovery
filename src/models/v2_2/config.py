"""The one place that names models, graphs, periods and parameters."""
from __future__ import annotations

import json
from pathlib import Path

from src.config import ROOT

CONFIG_PATH = Path(__file__).with_name("config.json")
RESULTS = ROOT / "experiments/results/v2_3"
CONFIG = json.loads(CONFIG_PATH.read_text())
