#!/usr/bin/env bash
# Runs the benchmark that the paper reports (v2.3). Expected runtime: under an hour on an Apple Silicon laptop.
# Results go to experiments/results/v2_3/. The run stops if results already exist there.

set -euo pipefail
cd "$(dirname "$0")"

if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 12))'; then
    echo "Error: Python 3.12 or higher is required (found $(python3 --version 2>&1))."
    exit 1
fi

[ -d .venv ] || python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt

echo "Commit: $(git rev-parse HEAD)"
.venv/bin/python -m src.models.v2_2.run "$@"
