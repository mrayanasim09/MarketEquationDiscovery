#!/usr/bin/env bash
# Runs the v2.1 benchmark and rebuilds its tables and figures.
# Author: Rayyan Asim (mrayanasim09@gmail.com)
#
# This script sequentially executes the full V2.1 benchmark pipeline.
# Expected runtime: about 20 hours on an Apple Silicon laptop.

set -euo pipefail

echo "==========================================================="
echo " Reproduction Pipeline: GNNs for Macroeconomic Forecasting"
echo "==========================================================="
echo ""

# Verify Python version (requires Python 3.10+)
PYTHON_CMD="python3"
if ! command -v $PYTHON_CMD &> /dev/null; then
    echo "Error: python3 is not installed."
    exit 1
fi

PY_VERSION=$($PYTHON_CMD -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')
if (( $(echo "$PY_VERSION < 3.10" | bc -l) )); then
    echo "Error: Python 3.10 or higher is required (found $PY_VERSION)."
    exit 1
fi

# Set up virtual environment
VENV_DIR="./.venv"
if [ ! -d "$VENV_DIR" ]; then
    echo "[1/2] Creating virtual environment at $VENV_DIR..."
    $PYTHON_CMD -m venv "$VENV_DIR"
fi

echo "[2/2] Installing requirements..."
"$VENV_DIR/bin/python" -m pip install --upgrade pip
if [ -f "requirements.txt" ]; then
    "$VENV_DIR/bin/python" -m pip install -r requirements.txt
else
    echo "Warning: requirements.txt not found."
fi

echo ""
echo "Starting benchmark pipeline..."
echo "Commit: $(git rev-parse HEAD)"
echo ""

# Ensure results directory exists
mkdir -p experiments/results/v2_1

# Step 1: Validate contract
echo ">>> [1/6] Validating v2.1 contract..."
"$VENV_DIR/bin/python" -m src.models.validate_v2_1_contract

# Step 2: Run benchmark engine
echo ">>> [2/6] Running benchmark engine (this will take several hours)..."
"$VENV_DIR/bin/python" -m src.models.run_benchmark_engine_v2_1 --execute 2>&1 | tee experiments/results/v2_1/execution_log.txt

# Step 3: Validate results
echo ">>> [3/6] Validating benchmark results..."
"$VENV_DIR/bin/python" -m src.models.validate_v2_1_results

# Step 4: Analyze results
echo ">>> [4/6] Analyzing results..."
"$VENV_DIR/bin/python" -m src.models.analyze_v2_1_results

# Step 5: Generate manuscript
echo ">>> [5/6] Generating manuscript..."
"$VENV_DIR/bin/python" -m src.models.generate_v2_1_manuscript

# Step 6: Generate report
echo ">>> [6/6] Generating summary report..."
"$VENV_DIR/bin/python" -m src.models.generate_v2_1_report

echo ""
echo "==========================================================="
echo " Pipeline Execution Complete"
echo "==========================================================="
echo ""
echo "Reproduction finished successfully."
