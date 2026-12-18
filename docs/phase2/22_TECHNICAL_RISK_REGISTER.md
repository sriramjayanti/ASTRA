# ASTRA — Technical Risk Register

| Risk ID | Risk Description | Likelihood | Impact | Affected Req | Mitigation Strategy |
|---|---|---|---|---|---|
| **RISK-01** | **R2 Blind Recovery Gap:** Baseline blind CRC pass is `0.0%` (`17–34%` mod Top-1, `3–19%` baud Top-1) vs. R2 targets (`>=90%` mod @ 10 dB, `>=80%` CRC @ 12 dB) | **HIGH** | **CRITICAL** (9 pts) | **R2** | Multi-window burst-aligned inference, OOD gate, decimated baud search, fix `OQPSK`/ASK sync, and targeted 16-class retraining on clean `source_id` split |
| **RISK-02** | **1 MS/s CPU Latency (`<30s`):** Full-file `1,000,000` samples on laptop CPU could exceed 30s without burst cropping | **MEDIUM** | **HIGH** (4 pts) | **NFR** | Vectorized $\mathcal{O}(N)$ energy burst segmentation (analyze active bursts, not empty noise), `RF(n_jobs=1)`, decimated IF baud search |
| **RISK-03** | **RTL-SDR Hardware / Hall RF Interference:** Live dongle missing or hall RF congested during MC-2 demo | **MEDIUM** | **HIGH** (10 pts) | **R1** | Official R1 explicitly allows *"a low-cost SDR or a declared recorded over-the-air capture"*; implement both `pyrtlsdr` + verified OTA IQ/WAV replay |
| **RISK-04** | **Windows `te-IN`/`hi-IN` Offline TTS:** Windows SAPI may lack Telugu voice pack | **MEDIUM** | **MEDIUM** (5 pts) | **R5** | Use browser **Web Speech API (`te-IN`, `hi-IN`)** in the 360px web UI + pre-rendered/phonetic WAV fallback + Web Audio buzzer |
| **RISK-05** | **PDF Generation DLL Issues:** `WeasyPrint` often fails on Windows without GTK | **LOW** | **MEDIUM** (7 pts) | **R3** | Standardize on pure-Python **`reportlab`** + `jinja2` HTML + `matplotlib` PNG embeds |
| **RISK-06** | **Scope Creep in 48h Window:** Over-building 25 separate screens or microservices | **MEDIUM** | **HIGH** | **All** | Enforce ADR-01 (local monolith) and 8 consolidated UI views |
