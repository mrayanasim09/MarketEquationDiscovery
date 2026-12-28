<#
.SYNOPSIS
Runs the v2.1 benchmark and rebuilds its tables and figures

.DESCRIPTION
This script sequentially executes the full V2.1 benchmark pipeline on Windows.
Expected runtime: about 20 hours on an Apple Silicon laptop.
Author: Rayyan Asim (mrayanasim09@gmail.com)
#>

$ErrorActionPreference = "Stop"

Write-Host "==========================================================="
Write-Host " Reproduction Pipeline: GNNs for Macroeconomic Forecasting"
Write-Host "==========================================================="
Write-Host ""

# Verify Python
$PythonCmd = "python"
if (-Not (Get-Command $PythonCmd -ErrorAction SilentlyContinue)) {
    Write-Error "Error: python is not installed or not in PATH."
    exit 1
}

$PyVersionStr = & $PythonCmd -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')"
$PyVersion = [version]"$PyVersionStr.0"
if ($PyVersion -lt [version]"3.10.0") {
    Write-Error "Error: Python 3.10 or higher is required (found $PyVersionStr)."
    exit 1
}

# Set up virtual environment
$VenvDir = "..\.venv"
if (-Not (Test-Path $VenvDir)) {
    Write-Host "[1/2] Creating virtual environment at $VenvDir..."
    & $PythonCmd -m venv $VenvDir
}

Write-Host "[2/2] Installing requirements..."
$PythonExec = Join-Path $VenvDir "Scripts\python.exe"
# Fallback to Unix-style if running PWSH on macOS/Linux
if (-Not (Test-Path $PythonExec)) {
    $PythonExec = Join-Path $VenvDir "bin\python"
}

& $PythonExec -m pip install --upgrade pip
if (Test-Path "requirements.txt") {
    & $PythonExec -m pip install -r requirements.txt
} else {
    Write-Host "Warning: requirements.txt not found." -ForegroundColor Yellow
}

Write-Host "`nStarting benchmark pipeline..."
Write-Host "Commit: $(git rev-parse HEAD)`n"

# Ensure results directory exists
$ResultsDir = "experiments\results\v2_1"
if (-Not (Test-Path $ResultsDir)) {
    New-Item -ItemType Directory -Force -Path $ResultsDir | Out-Null
}

# Step 1: Validate contract
Write-Host ">>> [1/6] Validating v2.1 contract..." -ForegroundColor Cyan
& $PythonExec -m src.models.validate_v2_1_contract

# Step 2: Run benchmark engine
Write-Host ">>> [2/6] Running benchmark engine (this will take several hours)..." -ForegroundColor Cyan
& $PythonExec -m src.models.run_benchmark_engine_v2_1 --execute 2>&1 | Tee-Object -FilePath "$ResultsDir\execution_log.txt"

# Step 3: Validate results
Write-Host ">>> [3/6] Validating benchmark results..." -ForegroundColor Cyan
& $PythonExec -m src.models.validate_v2_1_results

# Step 4: Analyze results
Write-Host ">>> [4/6] Analyzing results..." -ForegroundColor Cyan
& $PythonExec -m src.models.analyze_v2_1_results

# Step 5: Generate manuscript
Write-Host ">>> [5/6] Generating manuscript..." -ForegroundColor Cyan
& $PythonExec -m src.models.generate_v2_1_manuscript

# Step 6: Generate report
Write-Host ">>> [6/6] Generating summary report..." -ForegroundColor Cyan
& $PythonExec -m src.models.generate_v2_1_report

Write-Host "`n==========================================================="
Write-Host " Pipeline Execution Complete"
Write-Host "===========================================================`n"
Write-Host "`nReproduction finished successfully." -ForegroundColor Green
