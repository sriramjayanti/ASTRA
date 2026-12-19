#requires -Version 5.1
<#
.SYNOPSIS
    One-command start / setup for the ASTRA Phase-2 R1-R5 desktop workstation.

.DESCRIPTION
    - Creates .venv and installs requirements if missing (first clean-machine run).
    - Sets the language/voice/onboarding environment and launches the white
      R1-R5 desktop app.
    - -Tests runs the GUI + R3/R4/R5 tests with coverage.
    - -SetupOnly does just the dependency setup.
#>
param(
    [switch]$Tests,
    [switch]$SetupOnly
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $Root
$env:PYTHONIOENCODING = "utf-8"
$Python = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path -LiteralPath $Python)) {
    Write-Host "Creating .venv and installing requirements (first run)..." -ForegroundColor Cyan
    $PyVer = & python -c "import sys; print(f'{sys.version_info.major}.{sys.version_info.minor}')" 2>$null
    if ($PyVer -and $PyVer -notin @("3.10", "3.11")) {
        Write-Host "WARNING: Detected Python $PyVer. requirements.txt is pinned for Python 3.10-3.11 (pydantic-core==2.23.4)." -ForegroundColor Yellow
    }
    python -m venv .venv
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $Python -m pip install --upgrade pip
    & $Python -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    # Pre-flight check: auto-install newly added R3/R4 packages on existing .venv
    & $Python -c "import fastapi, starlette, pydantic, bcrypt, jwt, httpx, sniffio, reportlab, jinja2" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Missing R3/R4 dependencies detected in .venv; installing from requirements.txt..." -ForegroundColor Cyan
        & $Python -m pip install -r requirements.txt
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

if ($Tests) {
    & $Python -m pytest astra_gui/tests phase2/tests/test_r3_reporting.py phase2/tests/test_r4_security.py phase2/tests/test_crc_pipeline_diagnosis.py -q `
        --cov=astra_gui.src.core --cov=astra_gui.src.widgets.onboarding_dialog --cov=astra_gui.src.widgets.mobile_table --cov-report=term-missing
    exit $LASTEXITCODE
}

if ($SetupOnly) {
    Write-Host "Setup complete. Launch with .\start_astra_r5.ps1" -ForegroundColor Green
    exit 0
}

if (-not (Test-Path -LiteralPath (Join-Path $Root ".env"))) {
    Write-Host "WARNING: .env not found. R4 login needs ASTRA_JWT_SECRET / ASTRA_ANALYST_PASSWORD / ASTRA_ADMIN_PASSWORD." -ForegroundColor Yellow
    Write-Host "Copy .env.example to .env and set values before the R4 demo." -ForegroundColor Yellow
}

Write-Host "Launching ASTRA Phase-2 white workstation (R1-R5)..." -ForegroundColor Green
& $Python -m astra_gui.main
exit $LASTEXITCODE
