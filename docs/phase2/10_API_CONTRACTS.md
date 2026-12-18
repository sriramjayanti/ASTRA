# ASTRA — Backend & REST/SSE API Contracts

**Architecture:** Single FastAPI + Uvicorn ASGI service (`phase2/api/`) shared by Desktop Workstation, Mobile Web UI, Reporting, and Benchmark Dashboard.

---

## 1. Endpoint Specification

| Group | Method & Route | Purpose | Auth | Role | Rate Limit | Key Validation & Error Responses |
|---|---|---|---|---|---|---|
| **Auth** | `POST /api/v1/auth/login` | Issue JWT access token | Public | Any | `5/min` per IP | Pydantic email/username + password; `401` invalid creds; `429` rate limit |
| | `POST /api/v1/auth/logout` | Revoke active session | JWT | `analyst, admin` | `20/min` | `401` unauthenticated |
| | `GET /api/v1/auth/me` | Return current user & role | JWT | `analyst, admin` | `60/min` | Never returns `password_hash` |
| **Acquisition** | `POST /api/v1/captures/upload` | Upload `.iq/.bin/.npy/.wav/.sigmf-*` | JWT | `analyst, admin` | `10/min` | Allowed ext whitelist, magic-byte/header check, max size `50 MB`; `415`/`413`/`422` |
| | `POST /api/v1/captures/ota-replay` | Start recorded OTA replay | JWT | `analyst, admin` | `10/min` | Validates path within `approved_ota_dir` (no path traversal) |
| | `POST /api/v1/sdr/start` / `stop` | Start/stop live RTL-SDR stream | JWT | `analyst, admin` | `5/min` | `400` if no SDR attached; receive-only bounds check |
| | `GET /api/v1/captures` / `{id}` | List captures & metadata | JWT | `analyst, admin` | `60/min` | Never leaks server filesystem paths |
| **Analysis** | `POST /api/v1/analyses` | Queue Path A + B job | JWT | `analyst, admin` | `20/min` | Validates `capture_id`, `top_k in [1..5]` |
| | `GET /api/v1/analyses/{id}` | Get triage, recovery & candidates | JWT | `analyst, admin` | `120/min` | `404` missing; `payload_hex` masked unless authorized |
| | `GET /api/v1/analyses/{id}/events` | SSE live status stream | JWT | `analyst, admin` | `30/min` | Emits `TRIAGE_READY`, `RECOVERING`, `VALIDATED` |
| | `POST /api/v1/analyses/{id}/cancel` | Cancel active job | JWT | `analyst, admin` | `20/min` | Sets `CANCELLED` |
| | `GET /api/v1/analyses/{id}/visuals` | Spectrum, spectrogram, constellation JSON | JWT | `analyst, admin` | `60/min` | Downsampled JSON arrays (`<= 2048` pts) |
| **Reporting** | `POST /api/v1/reports/{analysis_id}` | Generate HTML/PDF report | JWT | `analyst, admin` | `10/min` | Format in `{html, pdf}` |
| | `GET /api/v1/reports/{id}/download` | Download report artifact | JWT | `analyst, admin` | `30/min` | Audited download |
| | `POST /api/v1/batch` | Run 50-capture batch summary | JWT | `analyst, admin` | `2/min` | Max 100 files; returns summary table |
| | `GET /api/v1/captures/{id}/sigmf` | Export `.sigmf-meta` + `.sigmf-data` | JWT | `analyst, admin` | `20/min` | SigMF v1.x compliant |
| **Benchmark** | `POST /api/v1/benchmarks/run` | Start reproducible R2 benchmark | JWT | `admin` | `2/hour` | `403` if role != `admin` |
| | `GET /api/v1/benchmarks/{id}` | Get SNR curves & Top-1 vs Top-K | JWT | `analyst, admin` | `60/min` | Read-only metrics |
| **Admin** | `GET /api/v1/admin/users` / `POST` | Manage users & roles | JWT | `admin` | `30/min` | `403` for `analyst`; `422` invalid role |
| | `GET /api/v1/admin/audit-logs` | View security audit trail | JWT | `admin` | `30/min` | `403` for `analyst` |
| | `GET /api/v1/health` | Liveness & manifest hash check | Public | Any | `60/min` | Returns `status` + `cuda_available` only (no secrets) |
