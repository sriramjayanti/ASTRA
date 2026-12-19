# ASTRA — Security & Data Protection Architecture (R4)

**Scope:** Authentication, RBAC, input/upload validation, rate limiting, secret hygiene, and audit logging.

---

## 1. Access-Control Matrix

| Action / Endpoint | Unauthenticated | `analyst` | `admin` |
|---|---|---|---|
| `POST /auth/login`, `GET /health` | Allow | Allow | Allow |
| Upload / Replay / SDR Start & Stop | `401 Unauthorized` | Allow | Allow |
| View Triage, Recovery, Reports, SigMF | `401 Unauthorized` | Allow | Allow |
| Run 50-Capture Batch | `401 Unauthorized` | Allow | Allow |
| Run Benchmark Suite (`POST /benchmarks/run`) | `401 Unauthorized` | **`403 Forbidden`** | Allow |
| Manage Users / Roles (`/admin/users`) | `401 Unauthorized` | **`403 Forbidden`** | Allow |
| View Audit Logs (`/admin/audit-logs`) | `401 Unauthorized` | **`403 Forbidden`** | Allow |

---

## 2. Controls & Failure Behavior

1. **Password Hashing:** `Argon2id` (`argon2-cffi`, fallback `bcrypt` if needed), never plaintext or SHA-256.
2. **JWT Sessions:** HS256 signed with `ASTRA_JWT_SECRET` loaded strictly from `.env` (`.gitignore` already excludes `.env*` and `*.key`); 8-hour expiry + server-side `sessions` revocation check.
3. **Upload & Input Validation:**
   - Extension whitelist (`.iq`, `.bin`, `.npy`, `.wav`, `.sigmf-data`, `.sigmf-meta`), size cap (`50 MB` default), safe UUID filenames (never trust client `filename` in filesystem paths), finite-value `NaN`/`Inf` check on IQ arrays.
4. **Rate Limiting (`slowapi`):**
   - `POST /auth/login`: `5/minute` -> `429 Too Many Requests`
   - `POST /captures/upload`, `POST /analyses`: `10–20/minute` -> `429`
   - Global API fallback: `120/minute` -> `429`
5. **Graceful Error Handling & Zero Leakage:** Global FastAPI exception handler catches unexpected errors, logs stack trace internally, and returns `{"detail": "Internal processing error", "request_id": "..."}` — never leaking local paths, `.env` values, or password hashes.
6. **Audit Trail:** Every login, failed auth (`401`), forbidden access (`403`), upload, SDR start/stop, report download, and admin action writes `{user_id, timestamp_utc, action, resource_id, status_code}` to `audit_logs`.
7. **RF Compliance:** Receive-only SDR operation; no TX capability anywhere in `phase2/sources/`.
