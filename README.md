# ASTRA — Autonomous Signal Triage, Recovery & Analysis

**Team Code:** `ASTRA` · **Submission:** ASTRA Signal Intelligence Platform · **Mode:** Receive-Only

> **Evaluator 2-Line Quickstart (R4 Security — Zero Hardcoded Secrets):**
> ASTRA uses a **login-first R4 security gate** with **no passwords or JWT secrets committed to Git**. Copy `.env.example` to `.env`, set your own `ASTRA_JWT_SECRET`, `ASTRA_ANALYST_PASSWORD`, and `ASTRA_ADMIN_PASSWORD` (4–128 chars), then run **`.\start_astra_r5.cmd`**.
> *(Automated tests, `pytest`, and CI/CD inject temporary throwaway environment variables automatically and do not require `.env`.)*

---

## Capabilities & Verified Results

| Core Capability | Description | Target | Observed Result | Status | Evidence |
|---|---|---|---|---|---|
| **Live Signal Triage** | Live SDR / OTA triage & queue | 3+ real transmissions, auto-queue, `<= 10 s` | 3 OTA + 3 live KiwiSDR; 22/22 bursts; max **`2.43 s`** | **PASS** | [EVIDENCE.md](EVIDENCE.md) · [RESULTS.md](RESULTS.md) |
| **Blind Recovery Benchmark** | Impaired synthetic benchmark | `>= 300` caps, `>= 8` mods, `>= 90%` mod, `>= 80%` CRC/mod | `324` + `18` OOD, `9` mods, **`93.06%`** mod, **`91.36%`** CRC (9/9 >= 80%), **`+73.46 pp`** Top-K gain | **PASS** | [RESULTS.md](RESULTS.md) |
| **Analyst Reports & SigMF** | PDF/HTML, frame structure, 50 batch, SigMF | Individual & batch reports + SigMF | `cap_0001` HTML/PDF, 50/50 batch (0 errors), SigMF v1.2 round-trip | **PASS** | [EVIDENCE.md](EVIDENCE.md) |
| **Security & RBAC** | `analyst`/`admin`, 403, 429, `.env`, JSONL log | Protected API, files & audit trail | FastAPI + JWT + bcrypt; 401/403/422/429 & audit verified | **PASS** | [SECURITY.md](SECURITY.md) |
| **Accessibility & i18n** | EN/TE/HI, alerts, 360 px, tour | 3 langs, icons/voice, 360 px >= 90, `<= 5` steps | `201/201/199` phrases, **`100.0/100`** desktop audit (`18/18`), 5-step tour | **PASS** | [docs/audit/ACCESSIBILITY_AND_NFR_AUDIT.md](docs/audit/ACCESSIBILITY_AND_NFR_AUDIT.md) |
| **Performance & Tests** | 1 MS/s CPU, tests, setup | `< 30 s`, `>= 60%` cov, E2E, 1-cmd start | `0.898 s` triage / `19.69 s` full, **`79%`** `phase2` cov, `start_astra_r5.cmd` | **PASS** | [docs/ops/TESTING_AND_SMOKE_TESTS.md](docs/ops/TESTING_AND_SMOKE_TESTS.md) |

### SIH RF Signal Analysis Alignment (`.IQ` / `.wav` GUI)
- **Parameter Identification:** Sampling rate, modulation (`ResNet1DV2` + `SpectrogramCNN2DV2` fusion; 10 locked classes deployed, 16-class retraining script ready), symbol rate (`XGBoostSymbolRateRanker`), CFO, SNR, plus blind interleaver/FEC identification (`astra_protocols/blind_chain.py`).
- **Demodulation:** FSK, QAM, PSK, ASK, OOK, MSK, plus live real-world `.wav` plugins (`CW_MORSE`, `RTTY`, `PSK31`, `AFSK_ASCII`, `POCSAG`, `AX.25`) with wideband IQ channelization.
- **Deinterleaving:** Block, convolutional, diagonal/helical, and pseudo-random.
- **FEC Decoding:** Convolutional (Viterbi), Reed-Solomon, concatenated, and LDPC.
- **Bitstream Correlation:** Preamble/sync detection, CRC-16/BCH validation, header/payload parsing, and `ASTRABitstreamCNNTransformer` structure estimation.

---

## Table of Contents

1. [Project Title and Overview](#1-project-title-and-overview)
2. [Problem Statement](#2-problem-statement)
3. [Proposed Solution](#3-proposed-solution)
4. [Key Features](#4-key-features)
5. [System Architecture](#5-system-architecture)
6. [Technology Stack](#6-technology-stack)
7. [AI, ML and Deep Learning](#7-ai-ml-and-deep-learning)
8. [Digital Signal Processing](#8-digital-signal-processing)
9. [Repository Structure](#9-repository-structure)
10. [Installation and Prerequisites](#10-installation-and-prerequisites)
11. [Environment Variables](#11-environment-variables)
12. [Running ASTRA](#12-running-astra)
13. [R1 — Real-Time Signal Triage](#13-r1--real-time-signal-triage)
14. [R2 — Measured Blind Recovery Benchmark](#14-r2--measured-blind-recovery-benchmark)
15. [R3 — Analyst Reports and Explainability](#15-r3--analyst-reports-and-explainability)
16. [R4 — Security and Role-Based Access](#16-r4--security-and-role-based-access)
17. [R5 — Accessibility and Localization](#17-r5--accessibility-and-localization)
18. [Non-Functional Requirements](#18-non-functional-requirements)
19. [Benchmark Results](#19-benchmark-results)
20. [Testing and Quality Assurance](#20-testing-and-quality-assurance)
21. [Demonstration Guide](#21-demonstration-guide)
22. [Screenshots and Visual Evidence](#22-screenshots-and-visual-evidence)
23. [Known Limitations](#23-known-limitations)
24. [Future Work](#24-future-work)
25. [Requirement Traceability and Evidence Index](#25-requirement-traceability-and-evidence-index)

---

## 1. Project Title and Overview

**ASTRA** (Autonomous Signal Triage, Recovery & Analysis — Team `ASTRA`) is a local-first, receive-only RF signal investigation and digital recovery workstation built in Python.

In plain terms: **ASTRA listens to recorded or live radio files, figures out what kind of digital signal is inside, measures its technical parameters, tries multiple mathematically valid decoding paths, and produces an auditable report showing what worked and why.**

- **Inputs:** Complex I/Q (`.iq`, `.bin`, `.npy`), `.wav`, SigMF v1.2 (`.sigmf-data` + `.sigmf-meta`), and live receive-only KiwiSDR streams (`wss://`).
- **Processing:** Burst detection, spectral DSP, dual-branch neural modulation classification, XGBoost symbol-rate ranking, bounded multi-hypothesis (`K=48`) synchronization/demodulation/FEC, CRC-16-CCITT verification, and blind CNN-Transformer region tagging.
- **Outputs:** Rapid triage readouts, recovered payloads/frame structure (or honest `FRAME_NOT_FOUND` / `Estimated (Unverified)`), white-theme HTML & ReportLab PDF analyst reports, Batch-50 summaries, SigMF v1.2 pairs, and append-only audit logs.
- **Intended users:** RF analysts, signal-monitoring engineers, researchers, and students (English, Telugu, and Hindi interfaces).

## 2. Problem Statement

Analyzing unknown radio transmissions manually is slow and fragile because real captures arrive with:
- Unknown modulation scheme and symbol (baud) rate.
- Carrier frequency offset (CFO), phase ambiguity, timing drift, AWGN, and fading.
- Unknown framing, interleaving, and forward error correction (FEC).
- High risk of false-positive interpretations when a single classifier guesses incorrectly.
- Difficulty reproducing decisions or auditing who accessed protected captures and payloads.

ASTRA pairs every challenge with an implemented, verifiable control: automated burst gating (R1), multi-hypothesis `K=48` beam recovery (R2), mathematical CRC-16-CCITT validation + rejection reasoning + SigMF v1.2 (R3), fail-closed JWT/bcrypt RBAC + audit trail (R4), and localized accessible UI (R5).

## 3. Proposed Solution

ASTRA separates **classification confidence** from **verified recovery**:
1. **Path A (Rapid Triage, `<= 10 s`):** Combines DSP energy/spectral features, `ResNet1DV2` (`0.65` weight), `SpectrogramCNN2DV2` (`0.35` weight), and `XGBoostSymbolRateRanker` to emit preliminary modulation, baud, CFO, and SNR estimates immediately.
2. **Path B (Multi-Hypothesis Recovery, `K=48` beam):** Evaluates up to 48 `(modulation, symbol_rate)` pairs through CFO/timing/phase recovery, demodulation, deinterleaving, FEC, and CRC-16-CCITT validation.
3. **Honest Evidence Gate:** A frame is labeled `CRC_PASS` **only** when computed CRC-16-CCITT equals received CRC. Unframed real OTA bursts without a known CRC match display CNN-Transformer predictions labeled explicitly as **`Estimated (Unverified)`** — never fabricated as verified payloads.

## 4. Key Features

| Feature | Description | Status | Evidence |
|---|---|---|---|
| Live KiwiSDR + OTA Replay | Receive-only streaming with SHA-256 provenance | **Implemented & Verified** | `phase2/sources/kiwisdr_client.py`, `r1_triage_tab.py` |
| Auto Burst Detection & Queue | `+8 dB` energy gate, hold 2 chunks, `Stop` button, 100-burst cap | **Implemented & Verified** | `test_r1_r4_ui.py` |
| Dual-Branch AI Fusion | `ResNet1DV2` (`0.65`) + `SpectrogramCNN2DV2` (`0.35`) | **Implemented & Verified** | `astra_fusion/src/inference.py` |
| `K=48` Multi-Hypothesis Beam | Rescues impaired bursts missed by Top-1 | **Implemented & Verified** | `r2_benchmark_official.json` (`+73.46 pp`) |
| HTML / PDF / SigMF v1.2 Reports | Welch PSD, constellation, rejection reasons, Batch-50 | **Implemented & Verified** | `test_r3_reporting.py` |
| Blind Structure Fallback | CNN-Transformer regions shown as `Estimated (Unverified)` | **Implemented & Verified** | `r3_reports_tab.py` |
| Protocol Plugin Decoders | `CW_MORSE`, `RTTY`, `PSK31`, `AFSK_ASCII`, `POCSAG` (BCH), `AX.25` (CRC-16-X.25) | **Implemented & Verified** | `astra_protocols/` (`11/11` tests) |
| Wideband Auto-Channelizer | PSD peak detect → DDC → LPF → decimate + `uint8`/`int16`/`int32` WAV | **Implemented & Verified** | `astra_protocols/channelizer.py` |
| Blind Interleaver & FEC ID | Entropy/periodicity ranking + Viterbi re-encode + QC-LDPC syndrome | **Implemented & Verified** | `astra_protocols/blind_chain.py` |
| Login-First R4 RBAC & Audit | FastAPI, HS256 JWT, bcrypt, 401/403/422/429, JSONL log | **Implemented & Verified** | `test_r4_security.py` |
| EN / TE / HI + 360 px + Tour | Dynamic localization, chime/TTS, mobile cards, 5-step tour | **Implemented & Verified** | `audit_r5_accessibility.py` (`100.0/100`) |
| `LearnedFusionMLP` | Trained MLP checkpoint (`43.33%` val) | **Implemented, Bypassed** | `fusion_config.yaml` uses `weighted_probability` |
| `PipelineScorer` XGBoost | 105-feature candidate scorer (`42k` train) | **Offline Artifact** | Not active in primary CLI heuristic ranker |

## 5. System Architecture

```mermaid
flowchart TD
    subgraph IN["Input Sources (Receive-Only)"]
        A1["Live SDR (kiwisdr wss / optional rtl-sdr)"]
        A2["Recorded OTA Replay (.iq / .wav / .npy)"]
        A3["SigMF v1.2 (.sigmf-data / .sigmf-meta)"]
    end
    subgraph SEC["R4 Security & Ingestion"]
        B1["FastAPI + HS256 JWT + bcrypt + Pydantic + Rate Limit"]
        B2["Burst Queue & Energy Gate (+8 dB, queue.Queue)"]
        B3["DSP Preprocessing (dc / norm / fft / welch psd / stft)"]
    end
    subgraph PATHA["Path A — Rapid Triage (<= 10 s)"]
        C1["ResNet1DV2 (2x2048 iq, 0.65)"]
        C2["SpectrogramCNN2DV2 (stft 128/32, 0.35)"]
        C3["Weighted Probability Fusion (16-head, 10 locked)"]
        C4["Symbol-Rate Estimator + XGBoost Ranker"]
    end
    subgraph PATHB["Path B — Recovery Beam (K=48)"]
        D1["Candidate Engine (mod x baud, K=48)"]
        D2["Sync & Demod (cfo / timing / phase / llr)"]
        D3["Deinterleave & FEC (viterbi / rs / ldpc)"]
        D4["CRC-16-CCITT Check (0x1acffc1d / 0xeb90)"]
        D5["CNN-Transformer (Estimated / Unverified)"]
    end
    subgraph OUT["Outputs & Accessible Workstation (EN / TE / HI)"]
        E1["R1 Live Triage & R2 Benchmark UI"]
        E2["R3 Reports (PDF / HTML / Batch-50 / SigMF)"]
        E3["R4 Access & JSONL Audit Log"]
    end
    A1 & A2 & A3 --> B1 --> B2 --> B3
    B3 --> C1 & C2 & C4
    C1 & C2 --> C3
    C3 & C4 --> D1 --> D2 --> D3 --> D4
    D4 -->|"crc pass"| E2
    D4 -->|"no known crc"| D5 --> E2
    C3 & C4 --> E1
    B1 --> E3
```

High-resolution vector diagram: [`docs/final/diagrams/architecture.svg`](docs/final/diagrams/architecture.svg) · Source: [`docs/final/diagrams/architecture.mmd`](docs/final/diagrams/architecture.mmd).

**Stage numbering note:** Historical docs referenced 14-, 15-, and 16-stage pipelines. The actual code organizes execution into **11 logical processing steps** (documented in [`docs/PIPELINE_FLOW.md`](docs/PIPELINE_FLOW.md)), cleanly separating logical stages, GUI tabs (`R1–R4` + `Workstation`), and ML output dimensions (`16` logits vs `10` locked classes). See [`ARCHITECTURE.md`](ARCHITECTURE.md), [`docs/architecture/HLD.md`](docs/architecture/HLD.md), and [`docs/architecture/LLD.md`](docs/architecture/LLD.md).

## 6. Technology Stack

| Technology | Version / Constraint | Category | Used By |
|---|---|---|---|
| Python | `3.10.11` (`>=3.10,<3.12`) | Core runtime | Entire project |
| NumPy / SciPy | `2.2.6` / `1.15.3` | DSP & math | `astra_*`, `phase2/` |
| PyTorch | `2.6.0+cu124` | Deep learning | `astra_modulation_v2/`, `astra_bitstream_transformer/` |
| XGBoost | `3.2.0` | Classical ML | `astra_symbol_rate/`, `astra_pipeline_scorer/` |
| scikit-learn / joblib | `1.7.2` / `1.6.0` | Classical ML / IO | `astra_random_forest/`, calibration |
| `reedsolo` | `>=1.7.0` | FEC | `astra_fec/` |
| PySide6 / pyqtgraph | `6.11.2` / `0.14.0` | Desktop GUI & plots | `astra_gui/` |
| PyOpenGL | `>=3.1.7` | Optional 3D view | `astra_gui/src/world3d/` |
| FastAPI / Starlette | `0.115.x` / `0.41.x` | Backend API | `phase2/api/server.py` |
| Pydantic | `2.9.x` (`core 2.23.4`) | Input validation | `phase2/api/server.py` |
| bcrypt / PyJWT | `4.2.x` / `2.10.x` | Security | `phase2/security/auth.py` |
| Matplotlib / ReportLab / Jinja2 | `>=3.9` / `4.2.x` / `3.1.x` | Reporting | `phase2/reporting/` |
| SigMF (v1.2 JSON schema) | Built-in serializer | Interoperability | `phase2/reporting/sigmf_export.py` |
| pytest / pytest-cov | `9.1.1` / `7.1.0` | QA & coverage | `tests/`, `phase2/tests/`, `astra_gui/tests/` |
| GitHub Actions / Docker | Workflow + Compose | CI/CD & container | `.github/workflows/ci.yml`, `Dockerfile`, `docker-compose.yml` |

*(SQLite is not required by the current runtime; persistence uses local filesystem artifacts + append-only JSONL audit logs. Uvicorn is optional for external ASGI hosting; the desktop UI uses Starlette `TestClient` in-process.)* Full table: [`TECH_STACK.md`](TECH_STACK.md).

## 7. AI, ML and Deep Learning

| Model | Architecture | Input → Output | Checkpoint | Active Status |
|---|---|---|---|---|
| `ResNet1DV2` | 1D Residual CNN | `(B, 2, 2048)` IQ → `16` logits | `checkpoints/astra_resnet1d_v2.pt` | **Active (`0.65` weight)** |
| `SpectrogramCNN2DV2` | 2D STFT CNN | STFT `(128, 32)` → `16` logits | `checkpoints/astra_spectrogram_cnn_v2.pt` | **Active (`0.35` weight)** |
| `WeightedProbabilityFusion` | Calibrated late fusion | Temp `1.5` each → `16` probs | `astra_fusion/configs/fusion_config.yaml` | **Active** |
| `LearnedFusionMLP` | MLP `544→256→128→16` | Embeddings + logits → `16` logits | `checkpoints/astra_learned_fusion.pt` | **Bypassed** (`43.33%` val) |
| `XGBoostSymbolRateRanker` | XGBoost ranker | Cyclostationary features → rank | `checkpoints/symbol_rate_ranker.joblib` | **Active** |
| `ASTRABitstreamCNNTransformer` | 1D CNN + Transformer | `(B, 6, 2048)` → `6` token classes | `checkpoints/bitstream_transformer/best_model.pt` | **Active (fallback)** |
| `RandomForestSupportEngine` | 2-head Random Forest | `38` features → family + quality | `checkpoints/random_forest_support.joblib` | **Offline / partial** (missing `ASK`/`32QAM`) |
| `PipelineScorer` | XGBoost + isotonic cal | `105` features → candidate score | `checkpoints/pipeline_scorer_xgb/` | **Offline artifact** |

**Modulation Capability Matrix (Schema `16` classes vs. `Locked-10` active fine-tuning):**

| Modulation | Classification (Locked-10) | Candidate Gen | Sync | Demod | R2 CRC @ >=12 dB | Evidence |
|---|:---:|:---:|:---:|:---:|---:|---|
| `BPSK` | Yes | Yes | Yes | Yes | **`100.00%`** (`18/18`) | `r2_benchmark_official.json` |
| `QPSK` | Yes | Yes | Yes | Yes | **`94.44%`** (`17/18`) | `r2_benchmark_official.json` |
| `8PSK` | Yes | Yes | Yes | Yes | **`83.33%`** (`15/18`) | `r2_benchmark_official.json` |
| `2-FSK` | Yes | Yes | Yes | Yes | **`94.44%`** (`17/18`) | `r2_benchmark_official.json` |
| `4-FSK` | Yes | Yes | Yes | Yes | **`88.89%`** (`16/18`) | `r2_benchmark_official.json` |
| `MSK` | Yes | Yes | Yes | Yes | **`83.33%`** (`15/18`) | `r2_benchmark_official.json` |
| `16QAM` | Yes | Yes | Yes | Yes | **`94.44%`** (`17/18`) | `r2_benchmark_official.json` |
| `OOK` | Yes | Yes | Yes | Yes | **`94.44%`** (`17/18`) | `r2_benchmark_official.json` |
| `4-ASK` | Yes | Yes | Yes | Yes | **`88.89%`** (`16/18`) | `r2_benchmark_official.json` |
| `UNKNOWN` | Yes (OOD) | — | — | — | `100.0%` OOD rejected (`18/18`) | `r2_benchmark_official.json` |
| `16PSK`, `DQPSK`, `32QAM`, `64QAM`, `256QAM`, `8-ASK` | Schema only | Registry | Registry | Registry | Not in Locked-10 run | [`docs/dsp/MODULATION_CAPABILITIES.md`](docs/dsp/MODULATION_CAPABILITIES.md) |

Deep dives: [`docs/ai_ml/ML_OVERVIEW.md`](docs/ai_ml/ML_OVERVIEW.md) · [`docs/ai_ml/DL_AND_NN_ARCHITECTURES.md`](docs/ai_ml/DL_AND_NN_ARCHITECTURES.md) · [`docs/ai_ml/TRAINING_AND_DATASETS.md`](docs/ai_ml/TRAINING_AND_DATASETS.md) · [`docs/ai_ml/EXPLAINABILITY_AND_CALIBRATION.md`](docs/ai_ml/EXPLAINABILITY_AND_CALIBRATION.md).

## 8. Digital Signal Processing

Key implemented equations and modules:
- **Burst power gate:** $P = \frac{1}{N} \sum_{n=0}^{N-1} |x[n]|^2$, triggered at `+8 dB` above noise floor with 2-chunk hold (`r1_triage_tab.py`, `phase2/streaming/burst_queue.py`).
- **CFO correction:** $x_{\text{corr}}[n] = x[n] e^{-j 2\pi \cdot \text{CFO} \cdot n / F_s}$ (`astra_synchronization/`).
- **Normalization:** $x_{\text{norm}} = (x - \mu_x) / (\sqrt{\mathbb{E}[|x|^2]} + \varepsilon)$ (`astra_symbol_rate/src/preprocessing.py`).
- **Soft-decision LLR:** $\text{LLR}(b) = \log \frac{P(b=0 \mid y)}{P(b=1 \mid y)}$ where supported (`astra_demodulation/`).
- **CRC-16-CCITT:** polynomial `0x1021`, init `0xFFFF`, cached lookup table (`astra_validation/src/crc.py`).

*Illustrative example (not a benchmark result):* A complex burst of mean power `1.0` over a noise floor of `0.01` yields a `100×` (`+20 dB`) ratio, crossing the `+8 dB` gate and queuing for Path A triage and Path B `K=48` recovery. Full reference: [`docs/dsp/DSP_ALGORITHMS.md`](docs/dsp/DSP_ALGORITHMS.md) · [`docs/dsp/SYNCHRONIZATION_AND_DEMODULATION.md`](docs/dsp/SYNCHRONIZATION_AND_DEMODULATION.md) · [`docs/dsp/FEC_AND_FRAME_RECOVERY.md`](docs/dsp/FEC_AND_FRAME_RECOVERY.md).

## 9. Repository Structure

```text
<PROJECT_ROOT>/
├── README.md, EVIDENCE.md, ARCHITECTURE.md, TECH_STACK.md, RUNNING_ASTRA.md
├── RESULTS.md, KNOWN_LIMITATIONS.md, FUTURE_WORK.md, SECURITY.md, CONTRIBUTING.md
├── requirements.txt, pyproject.toml, .env.example, Dockerfile, docker-compose.yml
├── start_astra_r5.cmd, start_astra_r5.ps1
├── .github/workflows/ci.yml
├── astra_gui/            # Login-first PySide6 R1–R4 + Workstation UI, i18n, voice, onboarding
├── astra_cli/            # Offline CLI analysis pipeline
├── astra_modulation_v2/  # ResNet1DV2, SpectrogramCNN2DV2, class schema
├── astra_fusion/         # Weighted probability fusion & config
├── astra_symbol_rate/    # Cyclostationary estimator + XGBoost ranker
├── astra_synchronization/, astra_demodulation/, astra_interleaver/, astra_fec/, astra_validation/
├── astra_bitstream_transformer/, astra_payload_explorer/, astra_explainability/
├── astra_protocols/      # Plug-in decoders (CW, RTTY, PSK31, AFSK/ASCII, POCSAG, AX.25), channelizer, blind FEC/ILV ID
├── phase2/               # Sources, streaming, triage, API, security, reporting, R2 benchmark, tests
├── models/, checkpoints/ # model_manifest.json and trained model weights
├── scripts/              # Benchmark, health check, accessibility audit, CPU perf scripts
├── tests/                # Fast CI smoke tests (18 tests)
├── outputs/              # Verified R1/R2/CPU performance JSON & PNG artifacts
└── docs/                 # 24 canonical docs + final diagrams, graphs, screenshots
```

## 10. Installation and Prerequisites

- **OS:** Windows 10/11 (primary desktop verified); Linux for headless CLI/CI/Docker.
- **Python:** `3.10–3.11` (verified `3.10.11`; `pydantic-core==2.23.4` pins target `3.10–3.11`).
- **Hardware:** Laptop CPU sufficient (CUDA optional; verified with `NVIDIA GeForce RTX 3050 A Laptop GPU`).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/validate_installation.py
```

Full instructions and troubleshooting: [`RUNNING_ASTRA.md`](RUNNING_ASTRA.md).

## 11. Environment Variables

| Variable | Required | Purpose | Safe Example |
|---|:---:|---|---|
| `ASTRA_JWT_SECRET` | Yes (R4) | HS256 JWT signing secret | `python -c "import secrets; print(secrets.token_urlsafe(48))"` |
| `ASTRA_ANALYST_PASSWORD` | Yes (R4) | `analyst` password (4–128 chars) | Set locally in `.env` |
| `ASTRA_ADMIN_PASSWORD` | Yes (R4) | `admin` password (4–128 chars) | Set locally in `.env` |
| `ASTRA_JWT_TTL_MINUTES` | No | Token TTL minutes | `120` |
| `ASTRA_CAPTURE_ROOT` | No | Allowed capture directory | `test_signals` |
| `ASTRA_EXPORT_ROOT` | No | Report/SigMF export directory | `docs/exports` |
| `ASTRA_AUDIT_LOG_PATH` | No | Append-only JSONL audit path | `docs/audit_log.jsonl` |
| `ASTRA_RATE_LIMIT_PER_MIN` | No | API request limit | `30` |
| `ASTRA_LOGIN_RATE_LIMIT_PER_MIN` | No | Login attempt limit | `5` |
| `ASTRA_DISABLE_ONBOARDING` / `ASTRA_DISABLE_VOICE` | No | Suppress tour/TTS in CI | `1` |

When `.env` is missing, R4 authentication **fails closed** (never falls back to a default password).

## 12. Running ASTRA

```powershell
# Recommended one-command startup (auto-checks Python & R3/R4 deps)
.\start_astra_r5.cmd

# Direct GUI launch
.\.venv\Scripts\python.exe -m astra_gui.main

# Official R2 benchmark (324 signal + 18 OOD captures, seed 20261219)
.\.venv\Scripts\python.exe scripts/run_mentor_r2_benchmark.py --mode official

# NFR 1 s @ 1 MS/s CPU check & R5 360 px accessibility audit
.\.venv\Scripts\python.exe scripts/perf_r5_1msps.py
.\.venv\Scripts\python.exe scripts/audit_r5_accessibility.py
```

## 13. R1 — Real-Time Signal Triage

- **R1.1 (PASS — stored evidence):** Receive-only public KiwiSDR (`phase2/sources/kiwisdr_client.py`) and declared recorded OTA replay (`astra_gui/src/widgets/r1_triage_tab.py`). Recorded OTA replays are distinct from synthetic captures.
- **R1.2 (PASS — verified):** Energy burst gate (`+8 dB`, hold 2 chunks), `queue.Queue`, continuous replay with `Stop` button, 100-burst cap, and clickable burst queue (`test_r1_metadata_validation_and_burst_gate`).
- **R1.3 (PASS — stored evidence):** `22/22` real bursts triaged `<= 10 s`; max queue-inclusive latency **`2.43 s`** (`outputs/mentor_demo/r1_measurements.json`).
- **R1.4 (PASS — stored evidence):** 3 SHA-256-distinct OTA recordings + 3 live KiwiSDR receptions (`outputs/mentor_demo/r1_independent_verification.json`).

![R1 Triage Latency](docs/final/graphs/r1_triage_latency.png)

## 14. R2 — Measured Blind Recovery Benchmark

- **R2.1 (`outputs/mentor_demo/r2_benchmark_official.json`):** `324` signal captures (`9` mods × `6` SNR `[0, 5, 10, 12, 15, 20]` dB × `6`/cell) + `18` OOD captures, fixed seed `20261219`, SHA-256 `5298028295001bb25e2fafbbe469fdec55c3445351a9325be0b60df3a621b0aa`, `324` unique payloads, `0` duplicates, separate ground truth.
- **R2.2:** Fusion Top-1 @ SNR >= 10 dB = **`93.06%`** (`201/216`, target >= 90%).
- **R2.3:** CRC-16 pass & exact payload @ SNR >= 12 dB = **`91.36%`** (`148/162`), **9/9 modulations >= 80%**.
- **R2.4:** Top-1 vs Top-K (`K=48`) CRC-16 pass = **`17.90%` → `91.36%` (`+73.46 pp`)**.
- **Benchmark integrity note:** No ground-truth modulation, baud, bit, or framing injection enters blind inference; OOD captures (`18/18` rejected as `UNKNOWN`) are excluded from signal denominators and reported separately.
- **UI walkthrough:** R2 opens with a step-by-step guide + **`Run 300+ Signals`** button and **`View Saved Evidence (315 captures)`** toggle.

![R2 Accuracy vs SNR](docs/final/graphs/r2_accuracy_vs_snr.png)
![R2 Per-Modulation CRC](docs/final/graphs/r2_per_mod_crc.png)
![R2 Top-K vs Top-1](docs/final/graphs/r2_topk_vs_top1.png)

## 15. R3 — Analyst Reports and Explainability

- **R3.1:** White-theme HTML + ReportLab PDF (`phase2/reporting/report_generator.py`) with Welch PSD, constellation, chosen params, and candidate rejection reasons (`test_r3_report_html_pdf_and_sigmf_roundtrip`).
- **R3.2:** Verified framed captures (`cap_0001`, `cap_0004`, `cap_0006`) show real `SYNC`, `HEADER / LEN`, `PAYLOAD`, and `CRC-16`. Unknown/unframed OTA bursts with CNN-Transformer regions show **`Estimated (Unverified)`** — never `CRC-16 Pass`.
- **R3.3:** Batch-50 (`phase2/reporting/batch_runner.py`) processed 50 real contiguous OTA slices (`67.35 s`, `0` errors; `0/50` CRC because slices are unframed).
- **R3.4:** SigMF v1.2 export & reopen (`phase2/reporting/sigmf_export.py`) verified round-trip.

## 16. R4 — Security and Role-Based Access

| Endpoint | Method | Auth | Allowed Roles | Validation | Rate Limit | Responses |
|---|---|---|---|---|---|---|
| `/health` | GET | None | Public | — | — | `200` |
| `/auth/login` | POST | None | Public | Pydantic (`422`) | Login limiter | `200`, `401`, `429` |
| `/api/analyze` | POST | JWT | `analyst`, `admin` | Path traversal (`422`) | API limiter | `200`, `401`, `403`, `429` |
| `/api/report/export` | POST | JWT | `analyst`, `admin` | Pydantic (`422`) | API limiter | `200`, `401`, `403`, `429` |
| `/api/batch` | POST | JWT | `admin` | Path traversal (`422`) | API limiter | `200`, `401`, `403`, `429` |
| `/api/audit-logs` | GET | JWT | `admin` | Query check | API limiter | `200`, `401`, `403`, `429` |
| `/api/admin/users` | GET/POST | JWT | `admin` | Pydantic (`422`) | API limiter | `200`, `401`, `403`, `429` |
| `/api/admin/users/{username}/active` | POST | JWT | `admin` | Pydantic (`422`) | API limiter | `200`, `401`, `403`, `429` |

Full details: [`SECURITY.md`](SECURITY.md) · [`docs/security/THREAT_MODEL.md`](docs/security/THREAT_MODEL.md) · [`docs/security/AUDIT_TRAIL_AND_RBAC.md`](docs/security/AUDIT_TRAIL_AND_RBAC.md).

## 17. R5 — Accessibility and Localization

- **EN / TE / HI:** `astra_gui/i18n/{en,te,hi}.json` (`201`/`201`/`199` phrases + `51` keys) with live header switcher (`astra_gui/src/core/i18n.py`).
- **Alerts & voice:** Icons (`✓`/`!`/`✕`), WCAG AA semantic colors, chime, and TTS speech (`astra_gui/src/core/voice.py`).
- **360 px desktop audit (`scripts/audit_r5_accessibility.py`):** **`100.0/100` (`18/18` checks, `0` critical issues, `0` horizontal scroll)**. *(Desktop PySide6 equivalent audit — not a browser Lighthouse score.)*
- **Onboarding:** 5-step replayable tour (`onboarding_dialog.py`, header `? Tour`).

## 18. Non-Functional Requirements

| NFR | Target | Measured Result | Evidence | Status |
|---|---|---|---|---|
| **NFR.1** | `1 s @ 1 MS/s` CPU `< 30 s` | `0.898 s` triage (`outputs/cpu_1msps_perf.json`) / `19.69 s` full | `scripts/perf_r5_1msps.py` | **PASS** |
| **NFR.2** | `>= 60%` test coverage | **`79%`** (`6,137` statements, `35/35` passed) | `pytest phase2/tests --cov=phase2` | **PASS** |
| **NFR.3** | Main-flow E2E test | `tests/test_smoke.py` (`18/18`) + GUI (`13/13`) | `astra_gui/tests/` | **PASS** |
| **NFR.4** | One-command setup + README | `start_astra_r5.cmd` auto-checks deps | `start_astra_r5.ps1 -SetupOnly` | **PASS** |

## 19. Benchmark Results

Authoritative raw counts, SNR breakdown, per-modulation CRC table, and R1 latency table live in [`RESULTS.md`](RESULTS.md).

## 20. Testing and Quality Assurance

```powershell
.\.venv\Scripts\python.exe -m pytest phase2/tests --cov=phase2 --cov-report=term -q
.\.venv\Scripts\python.exe -m pytest astra_gui/tests -q
.\.venv\Scripts\python.exe -m pytest tests/test_smoke.py phase2/tests/test_r4_security.py -q
.\.venv\Scripts\python.exe -m pytest astra_protocols/tests/test_protocols.py -v
.\.venv\Scripts\python.exe scripts/audit_r5_accessibility.py
```

Latest verified counts: `astra_protocols/tests` **`11/11`** · `phase2/tests` **`35/35` (`79%` cov)** · `astra_gui/tests` **`13/13`** · `tests/test_smoke.py` + `test_r4_security.py` **`20/20`** · `validate_installation.py` **PASSED** · `audit_r5_accessibility.py` **`100.0/100` (`18/18`)**. Details: [`docs/ops/TESTING_AND_SMOKE_TESTS.md`](docs/ops/TESTING_AND_SMOKE_TESTS.md) · [`docs/ops/CI_CD_AND_DOCKER.md`](docs/ops/CI_CD_AND_DOCKER.md).

## 21. Demonstration Guide

Step-by-step click-by-click walkthrough: [`docs/DEMO_GUIDE.md`](docs/DEMO_GUIDE.md).

<details>
<summary>Quick Demo Flow (Click to Expand)</summary>

1. Configure `.env` from `.env.example` and run `.\start_astra_r5.cmd`.
2. Sign in as `analyst` → **R1** → select **`Preset A (cap_0001): QPSK framed telemetry`** → **Start** → **Stop** → click burst row.
3. Open **R3 Reports** to inspect **`SYNC`**, **`HEADER / LEN`**, **`PAYLOAD`**, **`CRC-16`**, and export HTML/PDF or SigMF v1.2.
4. Open **R2 Benchmark** → **`View Saved Evidence (315 captures)`** (or **`Run 300+ Signals`**).
5. Open **R4 Access & Log** → confirm 403 as `analyst`, test 429, sign in as `admin` to view Audit Log.
6. Switch **`EN | తెలుగు | हिन्दी`**, resize to `360 px`, and click **`? Tour`**.

</details>

## 22. Screenshots and Visual Evidence

| R1 Live Triage | R2 Benchmark |
|---|---|
| ![R1 Live Triage](docs/final/screenshots/fig_r1_preset_triage.png) | ![R2 Benchmark](docs/final/screenshots/fig_r2_benchmark.png) |

| R3 Frame Structure | R4 Admin & Audit |
|---|---|
| ![R3 Frame Structure](docs/final/screenshots/fig_r3_frame_current.png) | ![R4 Audit Log](docs/final/screenshots/fig_r4_audit.png) |

| R5 Telugu (Desktop) | R5 Telugu (360 px) |
|---|---|
| ![R5 Telugu Desktop](docs/final/screenshots/fig_r1_telugu.png) | ![R5 Telugu 360px](docs/final/screenshots/fig_r1_telugu_360.png) |

## 23. Known Limitations

See [`KNOWN_LIMITATIONS.md`](KNOWN_LIMITATIONS.md): 16-class head vs. 10 locked benchmark classes; external OTA protocols (AX.25/FT8/ADS-B) unframed (`FRAME_NOT_FOUND` or `Estimated (Unverified)`); remote KiwiSDR instead of local RTL-SDR; host-dependent Windows `te-IN`/`hi-IN` TTS voice packs; `LearnedFusionMLP` bypassed; `pipeline_scorer_xgb` offline. Note: CRC-16 validates frame integrity under a configured profile and does not establish sender authenticity.

## 24. Future Work

See [`FUTURE_WORK.md`](FUTURE_WORK.md): protocol link-layer decoders (AX.25, FT8, RTTY, PSK31, ADS-B), local RTL-SDR/SoapySDR drivers, full 16-class retraining, active `PipelineScorer` integration, and parallelized R2 execution.

## 25. Requirement Traceability and Evidence Index

- **Master Matrix (all 24 checks):** [`EVIDENCE.md`](EVIDENCE.md)
- **Requirements & Compliance:** [`docs/REQUIREMENTS.md`](docs/REQUIREMENTS.md) · [`docs/COMPLIANCE_REPORT.md`](docs/COMPLIANCE_REPORT.md)
- **Architecture & Routing:** [`ARCHITECTURE.md`](ARCHITECTURE.md) · [`docs/architecture/HLD.md`](docs/architecture/HLD.md) · [`docs/architecture/LLD.md`](docs/architecture/LLD.md) · [`docs/PIPELINE_FLOW.md`](docs/PIPELINE_FLOW.md) · [`docs/routing/SIGNAL_ROUTING.md`](docs/routing/SIGNAL_ROUTING.md)
- **AI / ML / DSP:** [`docs/ai_ml/ML_OVERVIEW.md`](docs/ai_ml/ML_OVERVIEW.md) · [`docs/ai_ml/DL_AND_NN_ARCHITECTURES.md`](docs/ai_ml/DL_AND_NN_ARCHITECTURES.md) · [`docs/dsp/DSP_ALGORITHMS.md`](docs/dsp/DSP_ALGORITHMS.md) · [`docs/dsp/MODULATION_CAPABILITIES.md`](docs/dsp/MODULATION_CAPABILITIES.md)
- **Ops, Security & Data:** [`TECH_STACK.md`](TECH_STACK.md) · [`RUNNING_ASTRA.md`](RUNNING_ASTRA.md) · [`RESULTS.md`](RESULTS.md) · [`SECURITY.md`](SECURITY.md) · [`CONTRIBUTING.md`](CONTRIBUTING.md) · [`docs/audit/README.md`](docs/audit/README.md) · [`docs/data/DATA_FORMATS_AND_SIGMF.md`](docs/data/DATA_FORMATS_AND_SIGMF.md)
