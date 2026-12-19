# ASTRA — Architecture Decision Records (ADRs)

| ADR | Decision | Rationale | Alternatives Rejected |
|---|---|---|---|
| **ADR-01** | **Modular Local Monolith (`phase2/` + `astra_*`)** | Single FastAPI process + SQLite + in-process `astra_*` adapters avoids IPC latency, Docker microservice overhead, and cloud dependencies within 48h. | Microservices, Celery/Redis, cloud DBs |
| **ADR-02** | **Wrap `astra_*` via Adapters (Zero Duplication)** | `astra_cli/analyze.py` and all 14 stages already work; `phase2/receiver/` wraps them so CLI, GUI, API, and Benchmark share one DSP/ML core. | Rewriting DSP/ML inside `phase2/` |
| **ADR-03** | **Burst-Windowed Full-File Scan (No Silent `[:32768]` Crop)** | Scanning 1M samples via $\mathcal{O}(N)$ energy burst detection preserves NFR full-capture accounting without blowing the `<30s` CPU budget. | Truncating at 32k samples or running ResNet on 500 overlapping windows |
| **ADR-04** | **SQLite (WAL) + Protected Local Filesystem** | ACID transactions, zero external DB daemon, handles concurrent Path A/B writes cleanly while keeping large IQ/WAV files on disk with SHA-256 links. | PostgreSQL server or raw JSON files |
| **ADR-05** | **Dual UI: PySide6 Desktop + 360px Vanilla Web Companion** | PySide6 satisfies desktop 3D workstation; a lightweight 360px HTML/CSS/JS UI served by FastAPI satisfies mobile responsiveness, Web Speech `te-IN`/`hi-IN`, and Lighthouse ≥90. | Rewriting entire PySide6 app in React Native |
| **ADR-06** | **ReportLab + Jinja2 for Analyst Reports** | `jinja2` and `matplotlib` are already installed; `reportlab` generates PDFs cleanly on Windows without GTK/Cairo DLL issues (`WeasyPrint`). | WeasyPrint on Windows |
| **ADR-07** | **Separate `UNKNOWN`/OOD Gate from Classifier Softmax** | Treating `UNKNOWN` purely as a softmax class yielded `74%` noise FPR; gating by entropy + spectral flatness + RF `UNKNOWN` gives controllable OOD rejection. | Keeping uncalibrated 16-class argmax |
