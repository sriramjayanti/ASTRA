# ASTRA — Phase 2 Final Technology Stack

**Design Rule:** Single primary technology per responsibility, modular local monolith, zero paid APIs, zero mandatory internet connectivity.

| Block | Primary Technology | Purpose | Availability in `.venv` | Required Install | Offline | CPU / RAM Impact & Recommendation |
|---|---|---|---|---|---|---|
| **Core Runtime** | Python `3.10.11` | Host language | Verified (`3.10.11`) | None | Yes | Standard; 12 logical CPUs |
| **Numerics & DSP** | `numpy`, `scipy` (`scipy.signal`, `fft`) | IQ math, filtering, Welch PSD, STFT, resampling | Installed | None | Yes | Low memory; vectorization critical for `<30s` CPU target |
| **SDR & File I/O** | `pyrtlsdr` (RTL-SDR) + `SoapySDR` (optional) + `scipy.io.wavfile` + `sigmf` | Live SDR, OTA replay, WAV/IQ/SigMF | `pyrtlsdr`/`sigmf` missing | `pyrtlsdr`, `sigmf` (or lightweight JSON SigMF writer) | Yes | Bounded ring buffer (`<=16 MB`) prevents RAM spikes |
| **Streaming** | `collections.deque`, `queue.Queue`, `threading` / `concurrent.futures` | Ring buffer, bounded burst queue, async triage/recovery | Stdlib | None | Yes | Backpressure drops/summarizes if queue full |
| **ML Inference** | `torch 2.6.0+cu124`, `xgboost`, `scikit-learn`, `joblib` | ResNet1DV2, SpecCNN2DV2, LearnedFusionMLP, BitstreamTransformer, XGBoost rankers, RF support | Installed | None | Yes | CPU baseline mandatory; set RF `n_jobs=1` to eliminate ~180ms/call `joblib` overhead |
| **Backend API** | `fastapi`, `uvicorn`, `pydantic` | Shared REST API + SSE/WebSocket job updates | Missing | `fastapi`, `uvicorn[standard]` | Yes | Lightweight ASGI monolith (`<80 MB` RAM) |
| **Database** | `sqlite3` (WAL mode) + protected filesystem | Captures, bursts, jobs, triage, recovery, audit log | Stdlib | None | Yes | Zero external DB server; ACID transactions |
| **Security** | `argon2-cffi` (or `bcrypt`), `pyjwt`, `slowapi`, `python-dotenv` | Password hashing, JWT RBAC, `429` rate limit, `.env` secrets | Missing | `argon2-cffi`, `pyjwt`, `slowapi`, `python-dotenv` | Yes | Argon2id CPU-tunable; never logs secrets |
| **Desktop GUI** | `PySide6`, `pyqtgraph` | 3D scientific workstation | Installed | None | Yes | Reuses `astra_gui/`; add i18n + `closeEvent` cleanup |
| **Web / Mobile UI** | Vanilla HTML5, CSS3, JS (360px responsive) + Web Speech API | Mobile-ready 360px dashboard, Lighthouse ≥90, `te-IN`/`hi-IN` TTS | Built into browser + FastAPI static | None | Yes (browser TTS) / `pyttsx3` fallback | Avoids React/Node build chain in 48h hackathon |
| **Reporting** | `jinja2` + `matplotlib` + `weasyprint` or `reportlab` | HTML/PDF analyst reports & SNR curves | `jinja2`, `matplotlib` installed; `reportlab` missing | `reportlab` | Yes | `reportlab` has zero native GTK/Cairo Windows DLL pain |
| **Testing** | `pytest`, `pytest-cov`, `httpx` (`TestClient`) | Unit, API security, E2E, `>=60%` coverage | `pytest` installed; `pytest-cov` missing | `pytest-cov`, `httpx` | Yes | Single command: `pytest --cov=phase2` |
