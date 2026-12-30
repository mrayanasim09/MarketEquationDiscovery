"""The one place that names models, graphs, periods and parameters."""
from __future__ import annotations

import json
from pathlib import Path

CONFIG_PATH = Path(__file__).with_name("config.json")
CONFIG = json.loads(CONFIG_PATH.read_text())
