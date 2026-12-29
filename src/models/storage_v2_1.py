"""Where the saved v2.1 results are, and the columns of a metrics table."""
from __future__ import annotations

from src.config import ROOT

RESULTS = ROOT / "experiments/results/v2_1"
PROVENANCE = ["run_id", "git_commit", "dataset_version", "configuration_id", "execution_timestamp"]
METRIC_COLUMNS = PROVENANCE + ["model", "graph_variant", "seed", "horizon", "metric", "value", "origin_count"]
