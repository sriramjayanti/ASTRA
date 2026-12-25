# ASTRA — Audit Trail & RBAC Matrix (`HWA26-WM33`)

Back to [`README.md`](../../README.md) · Policy: [`../../SECURITY.md`](../../SECURITY.md)

| Endpoint / Action | Signed Out | `analyst` | `admin` |
|---|:---:|:---:|:---:|
| `GET /health` | 200 | 200 | 200 |
| `POST /auth/login` | 200 / 401 / 429 | — | — |
| `POST /api/analyze` | 401 | **200** | **200** |
| `POST /api/report/export` | 401 | **200** | **200** |
| `POST /api/batch` | 401 | **403** | **200** |
| `GET /api/audit-logs` | 401 | **403** | **200** |
| `GET / POST /api/admin/users` | 401 | **403** | **200** |
| R3 payload/frame view in UI | Cleared (`—`) | Visible | Visible |

Every critical action is appended to JSONL (`AuditLogger`, UTC timestamp, username, role, action, resource, HTTP status) with sensitive keys redacted.
