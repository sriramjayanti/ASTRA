# ASTRA — Security Policy & Controls (`HWA26-WM33`)

Back to [`README.md`](README.md) · Details: [`docs/security/THREAT_MODEL.md`](docs/security/THREAT_MODEL.md) · [`docs/security/AUDIT_TRAIL_AND_RBAC.md`](docs/security/AUDIT_TRAIL_AND_RBAC.md)

## 1. Receive-Only Policy
ASTRA is strictly **receive-only**. It performs no RF transmission and operates only on authorized public/ISM/recorded/synthetic captures.

## 2. Implemented Controls (`phase2/api/server.py`, `phase2/security/`)
- **Authentication:** `POST /auth/login` verifies passwords against **bcrypt** hashes and issues short-lived **HS256 JWT** tokens (`ASTRA_JWT_TTL_MINUTES`, default `120`).
- **Role-Based Access Control (RBAC):** Two roles — `analyst` and `admin`. Unauthorized role requests return **HTTP 403**.
- **Zero hardcoded secrets:** `UserStore` and `_get_jwt_secret()` fail closed if `.env` lacks `ASTRA_JWT_SECRET`, `ASTRA_ANALYST_PASSWORD`, or `ASTRA_ADMIN_PASSWORD`. `.env` is gitignored.
- **Input validation:** Pydantic models enforce types, lengths, and path-traversal rejection (`..` blocked → **HTTP 422**).
- **Rate limiting:** `SlidingWindowRateLimiter` protects login and API routes (**HTTP 429** with `Retry-After`).
- **Audit logging:** Append-only JSONL (`AuditLogger`) records UTC timestamp, user, role, action, resource, and status with sensitive-field redaction. Only `admin` can read `GET /api/audit-logs`.
- **Payload protection:** R3 payload/frame boxes are cleared when signed out; `POST /api/analyze` omits raw payload strings.

## 3. Supported Versions & Disclosure
Current submission tag: `phase2-final`. Report vulnerabilities privately to the repository maintainers without attaching `.env`, tokens, or private captures.
