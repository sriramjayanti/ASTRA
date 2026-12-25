# ASTRA — Testing & Smoke Tests (`HWA26-WM33`)

Back to [`README.md`](../../README.md) · CI: [`CI_CD_AND_DOCKER.md`](CI_CD_AND_DOCKER.md)

| Suite | Command | Verified Result |
|---|---|---|
| Phase-2 Backend + Coverage | `.\.venv\Scripts\python.exe -m pytest phase2/tests --cov=phase2 --cov-report=term -q` | **`35/35` passed, `79%` coverage** (`6,137` stmts) |
| GUI R1–R5 Suite | `.\.venv\Scripts\python.exe -m pytest astra_gui/tests -q` | **`13/13` passed** (`45.78 s`) |
| Fast CI Smoke & Security | `.\.venv\Scripts\python.exe -m pytest tests/test_smoke.py phase2/tests/test_r4_security.py -q` | **`20/20` passed** (`18` smoke + `2` security) |
| Installation Health | `.\.venv\Scripts\python.exe scripts/validate_installation.py` | **PASSED** (`7/7` models, `11/11` imports) |
| R5 Accessibility Audit | `.\.venv\Scripts\python.exe scripts/audit_r5_accessibility.py` | **`100.0/100`** (`18/18` checks, `0` critical) |
