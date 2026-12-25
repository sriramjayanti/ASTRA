# ASTRA — Threat Model (`HWA26-WM33`)

Back to [`README.md`](../../README.md) · Policy: [`../../SECURITY.md`](../../SECURITY.md)

| Threat | Mitigation in Code | HTTP / Outcome |
|---|---|---|
| Unauthorized role access | `require_role()` FastAPI dependency (`phase2/security/auth.py`) | **403 Forbidden** |
| Missing/expired/invalid JWT | `get_current_user()` HS256 verification | **401 Unauthorized** |
| Path traversal (`../etc/passwd`) | Pydantic `@field_validator("capture_file")` + root containment | **422 Unprocessable Entity** |
| Brute-force / flood requests | `SlidingWindowRateLimiter` (`phase2/security/rate_limit.py`) | **429 Too Many Requests** + `Retry-After` |
| Credential leakage in repo/logs | `.env` gitignored, bcrypt hashes, `redact_sensitive()` | Fail-closed if `.env` unset |
| Payload exposure to signed-out UI | `R3AnalystReportsTab.load_burst_result()` clears fields | Hidden until `analyst`/`admin` login |
