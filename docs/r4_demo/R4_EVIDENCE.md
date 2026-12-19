# R4 — Access, RBAC, Validation, Rate Limiting, Secrets and Audit Evidence

**Scope:** ASTRA Phase-2 R4 (MC-3) — protect the workstation and its REST API.
The white **R4 Access & Log** screen is now a real client of the R4 FastAPI app
(JWT + bcrypt + Pydantic validation + sliding-window rate limits + admin-only audit).

## Requirement mapping

| R4 check | Implementation / evidence | Result |
|---|---|---|
| **R4.1** Login with analyst/admin; each API/action checks role and returns 403 for the wrong role | `POST /auth/login` issues short-lived JWT for bcrypt-verified users (`analyst`, `admin`). `require_role` protects admin endpoints. Real run: analyst `GET /api/audit-logs` → **403**; analyst `GET /api/admin/users` → **403**; admin → **200**; analyst `POST /api/analyze` → **200** (allowed). The R4 screen shows the analyst a real 403 banner and hides admin cards. | **VERIFIED** |
| **R4.2** All inputs validated, main endpoints rate-limited (429), errors never crash | Pydantic request models + path-traversal guard. Real run: `capture_file=../etc/passwd` → **422**; real login limiter → **429** with `Retry-After`; malformed/short password → **422** with the submitted value **not echoed**; unhandled errors are logged and returned as generic 500. The desktop keeps running. | **VERIFIED** |
| **R4.3** Capture files/recovered payloads protected; passwords hashed; secrets only in `.env`; sensitive fields not exposed in responses/logs | Bcrypt hashes only; bootstrap passwords and JWT secret required from `.env` (no hardcoded fallback in production code; `.env` is gitignored). API capture paths resolve under the configured capture root. `POST /api/analyze` response omits `payload_hex`/`payload_ascii` (verified `False`). Login/user responses expose no password fields; validation errors redact input; audit logger redacts sensitive keys. R3 payload display/export is gated behind analyst/admin sign-in. | **VERIFIED** |
| **R4.4** Critical actions in audit log with user/time/action; viewable by admin | Persistent JSONL audit log records `LOGIN_SUCCESS`, `ANALYZE_CAPTURE`, `AUDIT_VIEW`, `USER_LIST`, `USER_CREATE`, `USER_ACTIVE`, plus R3 report/SigMF export events. Real run: admin read shows user, UTC timestamp, role, action, resource, HTTP status. Admin-only `GET /api/audit-logs`; analyst gets 403. | **VERIFIED** |

## Evidence files

| Path | What it shows |
|---|---|
| [`docs/r4_demo/demo_output.txt`](demo_output.txt) | Captured output of the R4 script: analyst/admin login, 403, 422 path traversal, 429, admin user list, admin audit entries |
| [`docs/r4_demo/audit_log.jsonl`](audit_log.jsonl) | Persistent real audit entries from the run (user/time/action/status) |
| [`docs/r4_demo/ui_r4_access.png`](ui_r4_access.png) | White R4 screen after admin sign-in with real users and session state |
| [`docs/r4_demo/R4_EVIDENCE.md`](R4_EVIDENCE.md) | This mapping |

## How to run the UI demo

1. Start the white workstation: `.\.venv\Scripts\python.exe -m astra_gui.main`.
2. Open **R4 Access & Log**. Enter the analyst password from `.env` and click
   **Sign In: Analyst**.
   - The role pill changes to `RF Analyst (analyst)`; R1 live capture and R3 batch
     are unlocked; the admin cards and audit table remain hidden and the page shows
     the real HTTP 403 from `GET /api/audit-logs`.
3. Click **Revoke Session**, then **Sign In: Admin** with the admin password from `.env`.
   - The **Admin — User Management** card and real audit table appear.
   - The audit table lists real API calls with user, time, action, resource and outcome.
4. Click **Trigger Rate Limit** to exercise the real login limiter; the UI reports
   HTTP 429, and the app stays responsive.
5. Optional: **Create User** / **Toggle Active** call the admin-only endpoints; an
   analyst attempt returns 403.

### Credentials / secrets

Do **not** paste secrets into source. The local demo `.env` (gitignored) currently
contains bootstrap values for `ASTRA_ANALYST_PASSWORD`, `ASTRA_ADMIN_PASSWORD` and
`ASTRA_JWT_SECRET`; replace them for any real deployment. `.env.example` documents
every required name and contains placeholders only. Production code raises a clear
configuration error if the JWT secret or bootstrap passwords are missing.

The R4 widget uses Starlette's in-process `TestClient` against the real FastAPI
application; the same `phase2.api:app` ASGI app can be served with any installed ASGI
server (for example Uvicorn, which is not required for the desktop demo).
No login, user, audit row or rate-limit result is simulated in the widget.

## Reproduce from the command line

```powershell
.\.venv\Scripts\python.exe scripts\demo_r4_security_rbac.py
.\.venv\Scripts\python.exe -m pytest phase2/tests/test_r3_reporting.py phase2/tests/test_r4_security.py -q
```

The script writes its own audit snapshot to `docs/r4_demo/audit_log.jsonl`.

**Last local test run:** `4 passed` for the R3/R4 backend suite; `16 passed` for the
GUI suite (including the real R4 login/403/429/audit UI test).
