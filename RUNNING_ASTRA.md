# ASTRA — Setup & Running Guide (`HWA26-WM33`)

Back to [`README.md`](README.md) · Troubleshooting & CLI commands verified on Windows 10/11 (`Python 3.10.11`).

## 1. Prerequisites
- Python **`3.10` or `3.11`** (verified on `3.10.11`; `pydantic-core==2.23.4` pins target `3.10–3.11`).
- ~2 GB disk space for `.venv` and checkpoints.
- Optional: CUDA GPU for accelerated PyTorch inference (laptop CPU works for all tests and benchmarks).

## 2. Clean-Machine Setup
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/validate_installation.py
```

## 3. Environment Configuration (Required for R4 Login)
```powershell
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(48))"
```
Edit `.env` and set your own values for:
- `ASTRA_JWT_SECRET` (paste generated random string)
- `ASTRA_ANALYST_PASSWORD` (any 4–128 chars)
- `ASTRA_ADMIN_PASSWORD` (any 4–128 chars)

Never commit `.env` to version control.

## 4. One-Command Startup
```powershell
.\start_astra_r5.cmd
```
`start_astra_r5.ps1` checks the Python version, creates `.venv` if absent, verifies all R3/R4 imports even when `.venv` already exists (auto-running `pip install -r requirements.txt` if anything is missing), and launches `python -m astra_gui.main`.

Use `-SetupOnly` to verify dependencies without opening the GUI, or `-Tests` to run the GUI + R3/R4/CRC test suite with coverage.

## 5. Benchmarks, Audits & Tests
```powershell
# Official R2 blind benchmark (324 signal + 18 OOD captures, seed 20261219)
.\.venv\Scripts\python.exe scripts/run_mentor_r2_benchmark.py --mode official

# NFR 1 s @ 1 MS/s CPU performance check
.\.venv\Scripts\python.exe scripts/perf_r5_1msps.py

# R5 360 px accessibility audit
.\.venv\Scripts\python.exe scripts/audit_r5_accessibility.py

# Phase-2 backend tests with coverage (>= 60% target)
.\.venv\Scripts\python.exe -m pytest phase2/tests --cov=phase2 --cov-report=term -q

# Fast CI smoke & security suite
.\.venv\Scripts\python.exe -m pytest tests/test_smoke.py phase2/tests/test_r4_security.py -q
```

## 6. Troubleshooting
| Symptom | Cause | Fix |
|---|---|---|
| `R4 API unavailable (ModuleNotFoundError...)` | Missing R3/R4 packages in `.venv` | Run `.\start_astra_r5.cmd` or `.\.venv\Scripts\python.exe -m pip install -r requirements.txt` |
| `ASTRA_JWT_SECRET is not configured` | Missing `.env` file | Copy `.env.example` → `.env` and fill the 3 R4 values |
| Native Telugu/Hindi TTS sounds English | OS lacks `te-IN`/`hi-IN` voices | Install Telugu/Hindi Windows speech packs (chime + romanized fallback always works) |
| `sklearn InconsistentVersionWarning` | Checkpoint pickled with `1.8.0`/`1.6.1`, runtime `1.7.2` | Harmless warning; inference verified working |
