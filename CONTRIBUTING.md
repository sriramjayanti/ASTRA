# ASTRA — Contributing Guide (`HWA26-WM33`)

Back to [`README.md`](README.md) · Setup: [`RUNNING_ASTRA.md`](RUNNING_ASTRA.md)

## 1. Development Workflow
1. Create a Python `3.10–3.11` virtual environment and install `requirements.txt`.
2. Copy `.env.example` → `.env` for local R4 testing (never commit `.env`).
3. Use Conventional Commits: `<type>(<scope>): <summary>` (e.g., `feat`, `fix`, `refactor`, `docs`, `test`, `ci`).
4. Keep changes modular and preserve existing test suites and checkpoint hashes unless explicitly updating models.

## 2. Verification Before Opening a Pull Request
```powershell
.\.venv\Scripts\python.exe scripts/validate_installation.py
.\.venv\Scripts\python.exe -m pytest tests/test_smoke.py phase2/tests/test_r4_security.py -q
.\.venv\Scripts\python.exe -m pytest astra_gui/tests -q
.\.venv\Scripts\python.exe -m pytest phase2/tests --cov=phase2 --cov-report=term -q
.\.venv\Scripts\python.exe scripts/audit_r5_accessibility.py
```

CI (`.github/workflows/ci.yml`) automatically runs `ruff check tests/test_smoke.py`, `validate_installation.py`, `tests/test_smoke.py`, `phase2/tests/test_r4_security.py`, and a Docker build check on pushes to `main`, `master`, `feat/**`, and `phase2-*` tags.
