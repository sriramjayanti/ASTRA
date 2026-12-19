#requires -Version 5.1
<#
.SYNOPSIS
    One-command launch of the ASTRA Phase 2 Mentor Connect 02 demonstration.

.DESCRIPTION
    Uses the repository's existing .venv, validates runtime dependencies and
    deployed checkpoint hashes, then starts the existing PySide6 desktop
    application with the PHASE 2 - MENTOR DEMONSTRATION workspace opened.

    No FastAPI backend is required for the current desktop build. No training
    or benchmark job is started automatically; previously completed verified
    benchmark artifacts are loaded by the workspace. The long benchmark can be
    launched from the R2 screen in a background worker.

.PARAMETER ValidateOnly
    Run startup validation and exit without opening the application.

.PARAMETER SkipValidation
    Skip the preflight validation (not recommended).

.EXAMPLE
    .\start_mentor_demo.ps1
#>
param(
    [switch]$ValidateOnly,
    [switch]$SkipValidation
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$env:PYTHONIOENCODING = "utf-8"

$Python = Join-Path $Root ".venv\Scripts\python.exe"
if (-not (Test-Path -LiteralPath $Python)) {
    Write-Host ""
    Write-Host "ERROR: Repository virtual environment not found:" -ForegroundColor Red
    Write-Host "  $Python"
    Write-Host ""
    Write-Host "Create it and install dependencies from the repository root:"
    Write-Host "  python -m venv .venv"
    Write-Host "  .\.venv\Scripts\python.exe -m pip install -r requirements.txt"
    Write-Host "  .\.venv\Scripts\python.exe -m pip install PySide6 pyqtgraph"
    exit 1
}

Write-Host ""
Write-Host "======================================================================" -ForegroundColor Cyan
Write-Host " ASTRA - PHASE 2 MENTOR CONNECT 02 DEMONSTRATION" -ForegroundColor Cyan
Write-Host "======================================================================" -ForegroundColor Cyan

if (-not $SkipValidation) {
    & $Python (Join-Path $Root "scripts\validate_mentor_demo.py")
    if ($LASTEXITCODE -ne 0) {
        Write-Host ""
        Write-Host "Preflight validation failed. The application was not launched." -ForegroundColor Red
        Write-Host "Fix the errors reported above and run .\start_mentor_demo.ps1 again."
        exit $LASTEXITCODE
    }
}

if ($ValidateOnly) {
    Write-Host "Validation-only mode complete."
    exit 0
}

# Existing desktop app only; no backend service is required for this build.
# ASTRA_MENTOR_DEMO=1 makes the UI open the mentor workspace immediately.
$env:ASTRA_MENTOR_DEMO = "1"
Write-Host "Launching ASTRA desktop application (mentor workspace)..." -ForegroundColor Green
Write-Host "Working directory: $Root"
Write-Host ""

& $Python -m astra_gui.main --mentor
$code = $LASTEXITCODE
if ($code -ne 0) {
    Write-Host ""
    Write-Host "ASTRA exited with code $code." -ForegroundColor Red
    Write-Host "Run the validator for details: .\.venv\Scripts\python.exe scripts\validate_mentor_demo.py"
}
exit $code
