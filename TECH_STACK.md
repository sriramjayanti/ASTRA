# ASTRA — Verified Technology Stack (`HWA26-WM33`)

Back to [`README.md`](README.md) · Source: `requirements.txt` & `scripts/validate_installation.py`

| Technology | Verified Version | Category | Primary Module | Purpose |
|---|---|---|---|---|
| Python | `3.10.11` | Core runtime | All | Target `>=3.10, <3.12` |
| NumPy | `2.2.6` | DSP / Core | `astra_*`, `phase2/` | Complex IQ arrays, FFT, vectorized math |
| SciPy | `1.15.3` | DSP / Core | `astra_symbol_rate/`, `astra_synchronization/` | Filtering, Welch PSD, STFT, resampling |
| PyTorch | `2.6.0+cu124` | ML / DL | `astra_modulation_v2/`, `astra_bitstream_transformer/` | CNN & Transformer inference (CPU/CUDA) |
| XGBoost | `3.2.0` | Classical ML | `astra_symbol_rate/`, `astra_pipeline_scorer/` | Symbol-rate ranking & offline scorer |
| scikit-learn | `1.7.2` | Classical ML | `astra_random_forest/`, calibration | RF support & isotonic calibration |
| joblib | `1.6.0` | Serialization | `astra_symbol_rate/`, `astra_random_forest/` | Load `.joblib` checkpoints |
| reedsolo | `>=1.7.0` | FEC | `astra_fec/` | Reed-Solomon error correction |
| PySide6 | `6.11.2` | GUI | `astra_gui/` | Login-first desktop workstation |
| pyqtgraph | `0.14.0` | Visualization | `astra_gui/src/widgets/` | Real-time waveform, PSD, constellation, bar charts |
| PyOpenGL | `>=3.1.7` | Visualization | `astra_gui/src/world3d/` | Optional 3D signal world canvas |
| Matplotlib | `>=3.9.0` | Reporting | `phase2/reporting/`, scripts | Static report/benchmark PNG plots |
| FastAPI / Starlette | `0.115.x` / `0.41.x` | Backend | `phase2/api/server.py` | REST API & in-process TestClient |
| Pydantic | `2.9.x` (`core 2.23.4`) | Validation | `phase2/api/server.py` | Request schemas & path-traversal checks |
| bcrypt / PyJWT | `4.2.x` / `2.10.x` | Security | `phase2/security/auth.py` | Password hashing & HS256 JWT tokens |
| ReportLab / Jinja2 | `4.2.x` / `3.1.x` | Reporting | `phase2/reporting/report_generator.py` | PDF and HTML analyst reports |
| httpx / sniffio | `0.27–0.29` | Testing / Client | `phase2/tests/`, R4 UI | FastAPI TestClient & HTTP fetches |
| pytest / pytest-cov | `9.1.1` / `7.1.0` | QA | `tests/`, `phase2/tests/`, `astra_gui/tests/` | Automated tests & coverage |
| GitHub Actions / Docker | Workflow + Compose | Ops / CI | `.github/workflows/ci.yml`, `Dockerfile` | Lint, smoke tests, container build check |
