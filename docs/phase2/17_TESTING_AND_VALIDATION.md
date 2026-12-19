# ASTRA — Testing, Coverage & Validation Architecture (NFR)

**Targets:** `>= 60%` statement coverage on new `phase2/` backend/logic code; `>= 1` full end-to-end integration test; one-command test execution (`pytest`).

---

## 1. Test Pyramid & Suites

| Test Suite | Location | Scope | Verification Criteria |
|---|---|---|---|
| **Existing Core & GUI** | `tests/`, `astra_gui/tests/` | V2 models, demod, GUI scenes/state | `25 passed` (`pytest -q`) |
| **Synthetic 8-Engine** | `astra_synthetic/tests/` | Payload, framing, FEC, interleaving, channel, orchestration | `196 passed` (`pytest astra_synthetic/tests -q`) |
| **Phase-2 Unit Tests** | `phase2/tests/unit/` | Burst detector, SNR/CFO estimators, modulation registry, Argon2id/JWT, SigMF writer | Deterministic pass, zero external hardware needed |
| **Phase-2 API & Security** | `phase2/tests/api/` | FastAPI `TestClient`: `401` unauth, `403` wrong role, `422` bad upload, `429` rate limit, audit log | Every R4 check verified automatically |
| **End-to-End Flow Test** | `phase2/tests/e2e/test_main_flow.py` | Login -> Upload synthetic IQ -> Path A Triage (`<=10s`) -> Path B Recovery -> HTML/PDF Report + SigMF Export + Audit Check | Full flow green in one command |
| **CPU Performance Test** | `scripts/benchmark_cpu_1msps.py` | `1,000,000` samples (`1s @ 1 MS/s`) on CPU (`device="cpu"`) | Wall-clock `< 30.0s` |

---

## 2. One-Command Execution & Coverage

- **Test Command:** `.venv\Scripts\python.exe -m pytest tests astra_gui/tests astra_synthetic/tests phase2/tests --cov=phase2 --cov-report=term-missing -q`
- **Startup Command:** `.\start_astra.ps1` (or `docker compose up --build`), which validates `.env`, initializes SQLite schema, verifies model SHA-256 manifest, starts Uvicorn (`http://127.0.0.1:8000` for Mobile/API), and optionally launches `python -m astra_gui.main`.
