# ASTRA — High-Level Design (`HWA26-WM33`)

Back to [`README.md`](../../README.md) · Overview: [`ARCHITECTURE.md`](../../ARCHITECTURE.md)

ASTRA is structured as a **single-host modular monolith** with zero external cloud dependencies during inference:
- **Presentation tier:** PySide6 login-first desktop application (`astra_gui/`) hosting R1, R2, R3, R4, and the advanced Workstation canvas.
- **Security & API tier:** FastAPI ASGI application (`phase2/api/server.py`) invoked in-process via Starlette `TestClient` inside the desktop client and exposable over HTTP via any ASGI server.
- **Processing tier:** Shared Python DSP + PyTorch + XGBoost core (`astra_*` + `phase2/`) executed in background `QThread` workers so the Qt UI thread never blocks.
- **Persistence tier:** Local filesystem artifacts (`.npy`, `.wav`, `.sigmf-data/.meta`, `.json`, `.csv`, HTML/PDF) plus append-only JSONL audit log (`docs/audit_log.jsonl`).
