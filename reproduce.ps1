<#
.SYNOPSIS
Runs the benchmark that the paper reports (v2.3) on Windows.

.DESCRIPTION
Expected runtime: under an hour on an Apple Silicon laptop.
Results go to experiments\results\v2_3\. The run stops if results already exist there.
#>

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Checked {
    param([string]$Command, [string[]]$Arguments)
    & $Command @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Command $Arguments failed with exit code $LASTEXITCODE" }
}

& python -c "import sys; sys.exit(sys.version_info < (3, 12))"
if ($LASTEXITCODE -ne 0) { throw "Python 3.12 or higher is required (found $(python --version))." }

if (-Not (Test-Path ".venv")) { Invoke-Checked python @("-m", "venv", ".venv") }
$Python = ".venv\Scripts\python.exe"
Invoke-Checked $Python @("-m", "pip", "install", "-r", "requirements.txt")

Write-Host "Commit: $(git rev-parse HEAD)"
Invoke-Checked $Python (@("-m", "src.models.v2_2.run") + $args)
