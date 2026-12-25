# ASTRA — CI/CD & Docker Configuration (`HWA26-WM33`)

Back to [`README.md`](../../README.md) · Tests: [`TESTING_AND_SMOKE_TESTS.md`](TESTING_AND_SMOKE_TESTS.md)

- **GitHub Actions (`.github/workflows/ci.yml`):** Triggers on pushes to `main`, `master`, `feat/**`, and tags matching `phase2-*` / `v*` (including `phase2-final`). Runs:
  1. `ruff check tests/test_smoke.py`
  2. `python scripts/validate_installation.py`
  3. `python -m pytest tests/test_smoke.py phase2/tests/test_r4_security.py --cov=astra_config --cov=astra_cli`
  4. Coverage XML upload + Docker Buildx container build verification (`Dockerfile`).
- **Docker Compose (`docker-compose.yml`):** Defines `astra-smoke`, `astra-health`, and `astra-security-tests` services for reproducible headless execution.
