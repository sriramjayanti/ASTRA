# ASTRA — Memory Context & Knowledge Graph

**Project:** ASTRA — Autonomous Signal Triage, Recovery & Analysis  
**Team:** HIVE MINDS (`HWA26-WM33`) · Seat 126 · Hall 4.1  
**Workspace:** `c:\Users\kpurn\OneDrive\Desktop\space tech models`  
**Git Remote:** `https://github.com/sriramjayanti/ASTRA.git`  
**Latest Pushed Commit:** `16b0205` on `origin/purnendra-phase2` (local `master`)

---

## 1. System Knowledge Graph

```mermaid
flowchart TB
  subgraph Sources["R1: Signal Ingestion & Live OTA"]
    KIWI["phase2/sources/kiwisdr_client.py<br/>(wss:// KiwiSDR IQ)"]
    DIALOG["astra_gui/src/widgets/live_sdr_dialog.py<br/>(LiveKiwiSDRDialog)"]
    SIGMF_IN["phase2/reporting/sigmf_export.py<br/>(load_sigmf)"]
  end

  subgraph Core["14/15-Stage Blind RF Recovery Engine (astra_cli/analyze.py)"]
    ING["Stage 1-2: Ingestion & DSP"]
    MOD["Stage 3: ResNet1DV2 + SpectrogramCNN2DV2 + RF Support"]
    SR["Stage 4: XGBoostSymbolRateRanker"]
    BEAM["Stage 5-11: Top-K Candidate Beam + Sync/Demod/FEC/CRC-16 + PipelineScorer"]
    BIT["Stage 12-14: BitstreamStructureModel + HeaderPayloadExplorer"]
    EXP["Stage 15: ExplainabilityEngine"]
  end

  subgraph Reporting["R3: Reporting, Batch & SigMF"]
    REP["phase2/reporting/report_generator.py<br/>(HTML Jinja2 + PDF ReportLab)"]
    BATCH["phase2/reporting/batch_runner.py<br/>(50-Capture Summary Table)"]
    SIGMF_OUT["phase2/reporting/sigmf_export.py<br/>(.sigmf-meta + .sigmf-data)"]
  end

  subgraph Security["R4: RBAC, Validation, Rate Limit & Audit"]
    ENV[".env (gitignored secrets)"]
    AUTH["phase2/security/auth.py<br/>(JWT + bcrypt: analyst, admin)"]
    RL["phase2/security/rate_limit.py<br/>(SlidingWindowRateLimiter -> 429)"]
    AUD["phase2/security/audit_log.py<br/>(docs/audit_log.jsonl + Redaction)"]
    API["phase2/api/server.py<br/>(FastAPI Secured REST API)"]
  end

  subgraph GUI["Desktop Workstation (PySide6 + PyQtGraph + OpenGL)"]
    MW["astra_gui/src/app/main_window.py"]
    PC["astra_gui/src/app/pipeline_controller.py"]
    TB["astra_gui/src/widgets/top_bar.py"]
    BQ["astra_gui/src/widgets/burst_queue.py"]
    SW["astra_gui/src/world3d/signal_world.py"]
  end

  KIWI --> DIALOG --> BQ --> MW
  SIGMF_IN --> Core
  MW --> PC --> Core
  Core --> SW
  Core --> REP
  Core --> SIGMF_OUT
  BATCH --> Core
  ENV --> AUTH --> API
  RL --> API
  AUD --> API
  API --> Core
  API --> Reporting
```

---

## 2. Trained Models & Verified Benchmarks

| Component | Architecture / Stack | Verified Result |
|---|---|---|
| Modulation Classifier (`ResNet1DV2` + `SpectrogramCNN2DV2` + Fusion) | 1D ResNet + 2D Spectrogram CNN (all 28 `CSPB.ML.2018R2` batches + Locked-10) | `92.33%` live (`N=300, SNR>=10 dB`); `91.11%` in R2 315-capture benchmark |
| Support Classifier (`RandomForestSupportEngine`) | scikit-learn `1.8.0` | `96.67%` family validation accuracy |
| Symbol Rate Ranker (`XGBoostSymbolRateRanker`) | XGBoost (28 `CSPB.ML.2018R2` batches + FSK/continuous bauds) | `93.75%` recall, `77.78%` Top-1 (`N=48`) |
| Bitstream Structure (`BitstreamStructureModel`) | 1D CNN + Transformer | `99.40%–99.76%` token accuracy |
| Pipeline Scorer (`PipelineScorer`) | XGBoost + IsotonicRegression | `Top-1 Recall=1.00, MRR=1.00, AUC=1.00` |

### R2 Benchmark (`scripts/run_r2_benchmark.py`, Fixed Seed `2026`, 315 Captures)
- **Modulation Accuracy @ SNR ≥ 10 dB:** `91.11%` (Target ≥ `90%`) — **PASS**
- **CRC-16 Pass @ SNR ≥ 12 dB:** Top-1 `91.11%` vs Top-K Beam `99.26%` (**`+8.15%`** gain, Target ≥ `80%`) — **PASS**
- **Per-Modulation CRC Pass @ SNR ≥ 12 dB:** `BPSK 100.0%`, `QPSK 100.0%`, `8PSK 100.0%`, `2-FSK 100.0%`, `4-FSK 100.0%`, `MSK 100.0%`, `16QAM 100.0%`, `OOK 100.0%`, `4-ASK 93.3%`
- **Artifacts:** `docs/r2_benchmark_plot.png`, `docs/r2_benchmark_report.json`

---

## 3. Phase-2 Requirements Status Matrix

| Req | Scope | Status | Key Implementation / Verification |
|---|---|---|---|
| **R1** | Live SDR capture & streaming triage (<10s, 3+ real transmissions) | Complete | `scripts/live_kiwisdr_triage.py`, `LiveKiwiSDRDialog`, `BurstQueueWidget` (`6.9s–8.9s` across 5 live KiwiSDR bands) |
| **R2** | 300+ impaired captures, ≥90% mod @ ≥10 dB, ≥80% CRC @ ≥12 dB, Top-K vs Top-1 | Complete | `scripts/run_r2_benchmark.py` (`315` captures, `91.11%` mod, `99.26%` CRC) |
| **R3** | HTML/PDF report (spectrum, constellation, rejection reasons, payload structure), 50-capture batch, SigMF | Complete | `phase2/reporting/` (`report_generator.py`, `batch_runner.py`, `sigmf_export.py`), GUI `EXPORT REPORT`, `pytest phase2/tests/test_r3_reporting.py` (`2 passed`) |
| **R4** | RBAC (`analyst`, `admin`, `403`), input validation, rate limiting (`429`), `.env` + `bcrypt`, audit log | Complete | `phase2/security/` + `phase2/api/server.py`, `pytest phase2/tests/test_r4_security.py` (`2 passed`), `scripts/demo_r4_security_rbac.py` |
| **R5** | Telugu & Hindi i18n, voice/buzzer cues, 360px mobile layout + Lighthouse ≥90, ≤5-step onboarding | Pending | Next Phase-2 item (MC-4) |
| **NFR** | <30s on 1s @ 1 MS/s CPU, ≥60% Phase-2 test coverage, E2E test, 1-command setup + README | Pending | Next Phase-2 item (MC-4) |

---

## 4. GUI & Operational Notes
- **Frontend Stack:** PySide6 (Qt 6) + PyQtGraph + PyQtGraph OpenGL (`GLViewWidget`) + QSS (`astra_gui/`).
- **Important Fixes Applied (`16b0205`):**
  - Removed standalone `LIVE CAPTURE` button; kept `OPEN CAPTURE -> Dataset / Capture File...` and `Live OTA (KiwiSDR Broadcaster Stream)...`.
  - Fixed `TOP-K CANDIDATES` overlay parenting/visibility above `QOpenGLWidget`.
  - Wired continuous KiwiSDR streaming into `BurstQueueWidget` until `STOP` without hijacking active bottom tabs or auto-restarting the main 15-stage screen.
  - Added `EXPORT REPORT` button in `TopBarWidget` for one-click HTML + PDF + SigMF export.
- **Note on Live KiwiSDR CRC:** Real over-the-air HF/VLF KiwiSDR stations (CW/SSB/beacons/time signals) do not use ASTRA's `CRC-16-CCITT` framing, so CRC honestly reports `FAIL` on `UNKNOWN` OTA signals. Use `RUN DEMO ('hi hello')` or `test_signals/` to demonstrate `CRC: PASS`.

---

## 5. Quick Run Commands
- **Desktop GUI:** `python astra_gui/main.py`
- **R2 Benchmark (315 captures):** `python scripts/run_r2_benchmark.py`
- **R3 Demo (Single Report + SigMF + 50-Capture Batch):** `python scripts/demo_r3_report_and_batch.py`
- **R4 Demo (RBAC 403 + Rate Limit 429 + Audit Log):** `python scripts/demo_r4_security_rbac.py`
- **Secured API Server:** `uvicorn phase2.api.server:app --reload`
- **R3 + R4 Automated Tests:** `pytest phase2/tests/test_r3_reporting.py phase2/tests/test_r4_security.py -v`
