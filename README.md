# ASTRA: Autonomous Signal Triage, Recovery & Analysis

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Architecture](https://img.shields.io/badge/Architecture-14--Stage%20Pipeline-emerald.svg)](ARCHITECTURE.md)
[![Verified Results](https://img.shields.io/badge/Benchmark-1050%20Captures%20Verified-brightgreen.svg)](RESULTS.md)
[![Tech Stack](https://img.shields.io/badge/Stack-PyTorch%20%7C%20SciPy%20%7C%20XGBoost%20%7C%20PySide6-blueviolet.svg)](TECH_STACK.md)

**ASTRA** is a state-of-the-art, production-grade autonomous intelligence system for blind radio frequency (RF) signal demodulation, parameter estimation, synchronization, forward error correction (FEC), deinterleaving, and bitstream/payload extraction.

ASTRA transforms raw, unlabelled, channel-impaired I/Q and WAV captures into fully decoded, validated digital frames and recovered application payloads without prior knowledge of modulation, baud rate, framing, interleaver structure, or FEC coding.

> **⚡ Evaluator / Judge 2-Line Quickstart (R4 Security — Zero Hardcoded Secrets):**  
> Because ASTRA uses a **login-first R4 security gate** with **no passwords or JWT secrets stored in Git**, copy `.env.example` → `.env`, set your own `ASTRA_JWT_SECRET`, `ASTRA_ANALYST_PASSWORD`, and `ASTRA_ADMIN_PASSWORD` (any 4–128 chars), then run **`.\start_astra_r5.cmd`**.  
> *(Headless automated tests, CI/CD, and `pytest` inject temporary throwaway env vars automatically and do not require `.env`.)*

---

## 🎯 Mentor Connect 02 — Phase 2 R1 & R2 Demonstration

**Launch the verified demonstration workspace with one command (PowerShell, from the repo root):**

```powershell
.\start_mentor_demo.ps1
```

This uses the existing `.venv`, validates dependencies and checkpoint SHA-256 hashes, and opens the existing PySide6 app directly in **PHASE 2 — MENTOR DEMONSTRATION** (Requirement Overview · R1 Live Signal Triage · R2 Blind Recovery Benchmark · Technical Evidence). Normal launch (`python -m astra_gui.main`) still opens the workstation; its top bar has a **PHASE 2 — MENTOR DEMO** button. No backend is required; no training/benchmark starts at launch.

**Current verification: 8 VERIFIED · 0 FAILED** (authoritative table: [`outputs/mentor_demo/requirements.json`](outputs/mentor_demo/requirements.json)):

- **R1.1–R1.4 VERIFIED** — 3 real recorded OTA replays + 3 distinct live RF transmissions (remote public KiwiSDR; no local RTL-SDR), 22 bursts auto-detected/queued/triaged, max queue-inclusive latency **2.43 s** vs 10 s target.
- **R2.1 VERIFIED** — 324 impaired captures + 18 OOD, 9 modulations, SNR 0–20 dB, seed `20261219`, independent payloads, separate ground truth.
- **R2.2 VERIFIED** — Fusion **93.06%** (201/216) at SNR ≥ 10 dB; accuracy-vs-SNR + confusion matrix.
- **R2.3 VERIFIED** — per-modulation CRC ≥ 80% at SNR ≥ 12 dB: **9/9 modulations pass**; overall **91.36%** (148/162); 8PSK and MSK are the tightest at 83.33%; 0 false positives.
- **R2.4 VERIFIED** — Top-1 vs Top-48 beam: **17.90% → 91.36%** (**+73.46 pp**, relative +410.39%), 119 captures rescued, 0 false positives.

**Start here:** [`docs/mentor_demo/MENTOR_DEMO_GUIDE.md`](docs/mentor_demo/MENTOR_DEMO_GUIDE.md) (5-minute click-by-click script) · [`docs/mentor_demo/RESULTS_SUMMARY.md`](docs/mentor_demo/RESULTS_SUMMARY.md) (full numbers/limitations) · [`docs/mentor_demo/README.md`](docs/mentor_demo/README.md) (evidence index) · [`docs/mentor_demo/R1_EVIDENCE.md`](docs/mentor_demo/R1_EVIDENCE.md) · [`docs/mentor_demo/R2_INTEGRITY_AUDIT.md`](docs/mentor_demo/R2_INTEGRITY_AUDIT.md).


---

## R3 & R4 - Analyst Reports, Batch, SigMF and Secure Access (new white workstation)

The normal launch now opens the updated white **R1 Live Triage / R2 Benchmark / R3 Reports / R4 Access & Log** workstation:

```powershell
.\.venv\Scripts\python.exe -m astra_gui.main
```

Sign in through **R4 Access & Log** first (credentials/secrets are in the gitignored
`.env`; `.env.example` documents every name). The R4 screen then unlocks R3 capture
reporting/SigMF export and the R1 KiwiSDR live capture.

### First-Time R4 Setup (Runner Chooses Credentials)

No passwords or JWT secrets are hardcoded in the repository (zero-secrets policy).
Each user/evaluator creates their own local `.env` before using **R4 Access & Log**:

```powershell
# 1. Copy the template to a local, gitignored .env file
Copy-Item .env.example .env

# 2. Generate a random JWT secret
.\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(48))"
```

Edit `.env` and replace the 3 placeholders with your own values:
- `ASTRA_JWT_SECRET` — the generated random string
- `ASTRA_ANALYST_PASSWORD` — any password you choose (**4–128 characters**)
- `ASTRA_ADMIN_PASSWORD` — any password you choose (**4–128 characters**)

Then launch with the one-command script (which auto-installs any missing R3/R4
packages even if `.venv` already exists; **Python 3.10–3.11 recommended**):

```powershell
.\start_astra_r5.cmd
```

> **Note:** R1 (live triage), R2 (blind benchmark), R3 (offline reporting), and R5
> (languages/voice/360px/onboarding) do **not** require `.env` or login. Only R4's
> protected login/API endpoints require `.env` — if `.env` is missing, R4
> intentionally fails closed rather than falling back to a default password.

- **R3 Reports** - preloads the real verified R2 capture (`cap_0001`) after sign-in; exports
  white HTML + PDF reports (spectrum, constellation, chosen parameters, candidate
  rejection reasons, payload + SYNC/HEADER/PAYLOAD/CRC structure), SigMF v1.2 pairs
  with reopen verification, and runs a Batch-50 folder with CSV/JSON/HTML summaries.
  If the legacy fast path finds no CRC-valid frame, Batch-50 automatically retries with
  the R2 Top-K evidence beam; on the 50-signal GUI test set this improved 16/50 to
  **42/50** passes (42/42 payload exact, 0 false positives, 284.7 s total).
  Evidence: [`docs/r3_demo/R3_EVIDENCE.md`](docs/r3_demo/R3_EVIDENCE.md).
- **R4 Access & Log** - real FastAPI (JWT + bcrypt) login as analyst/admin, real 403s,
  422 validation/path-traversal blocks, 429 rate limiting, admin-only real audit trail,
  and hashed users/secrets configuration. Evidence: [`docs/r4_demo/R4_EVIDENCE.md`](docs/r4_demo/R4_EVIDENCE.md).
- **KiwiSDR live capture** - R1 → Start Live Capture uses the public KiwiSDR handshake
  (`cfg_loaded`), honours the **Capture Time (seconds)** field, and is receive-only.
  A real 5 s capture is saved in `docs/r3_demo/live_capture/`.
- **R3 batch inputs** - 50 real contiguous OTA slices are in `docs/r3_demo/batch_50_real/`.
  They are unframed, so the honest batch CRC result is 0/50; all 50 are processed and
  summarised with 0 errors.

---

## R5 - Telugu/Hindi, voice alerts, 360px layout and onboarding

Use the one-command launcher (or the normal Python command):

```powershell
.\start_astra_r5.cmd
# or
.\.venv\Scripts\python.exe -m astra_gui.main
```

- **Languages:** top-bar `EN | తెలుగు | हिन्दी` switch. Translations live in
  `astra_gui/i18n/{en,te,hi}.json`; the R1-R4 screens, table headers, combos,
  status badges, alerts and onboarding all refresh without losing session state.
  The choice is persisted in `.astra_r5_state.json`.
- **Voice / buzzer:** header Voice toggle. Cues fire on R1 burst/triage, R3
  Batch-50 completion and R4 403/429 alerts. Native `te-IN`/`hi-IN` voice is used
  when installed; otherwise the app falls back to the Windows SAPI voice with a
  romanised speech string plus a subtle chime. Use the non-reading global alert
  banner (icon + semantic colour) alongside speech.
- **360px layout:** below 760px the top navigation collapses to a fixed bottom
  R1-R4 bar, pair grids stack, wide tables become stacked key-value cards, and
  controls use 44px tap targets. Automated audit:
  `.venv\Scripts\python.exe scripts\audit_r5_accessibility.py` (100/100,
  zero critical issues, no horizontal scroll at 360px).
- **Onboarding:** exactly 5 steps, auto-shown on first launch, persisted via
  `.astra_r5_state.json`; replay from the header `? Tour` button. Use
  `ASTRA_DISABLE_ONBOARDING=1` to suppress it for scripted runs.
- **Evidence/demo checklist:** [`docs/r5_demo/R5_EVIDENCE.md`](docs/r5_demo/R5_EVIDENCE.md).

### NFR - performance, tests and one-command setup

```powershell
# Tests (GUI + R3/R4/CRC) with coverage
.\.venv\Scripts\python.exe -m pytest astra_gui/tests phase2/tests/test_r3_reporting.py phase2/tests/test_r4_security.py phase2/tests/test_crc_pipeline_diagnosis.py -q
# 1 s @ 1 MS/s CPU performance check (target < 30 s)
.\.venv\Scripts\python.exe scripts\perf_r5_1msps.py
# R5 desktop accessibility / 360px audit
.\.venv\Scripts\python.exe scripts\audit_r5_accessibility.py
```

Environment variables: R4 needs `ASTRA_JWT_SECRET`, `ASTRA_ANALYST_PASSWORD`,
`ASTRA_ADMIN_PASSWORD` in `.env` (see `.env.example`); optional R5 switches are
`ASTRA_DISABLE_ONBOARDING=1` and `ASTRA_DISABLE_VOICE=1`.

## ⚡ Judge Quick Start (3-Minute Evaluation)

### 1. Installation
```bash
# Clone the repository
git clone https://github.com/sriramjayanti/ASTRA.git
cd ASTRA

# Set up virtual environment
python -m venv .venv
# On Windows:
.venv\Scripts\activate
# On Linux/macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Verify System Health
```bash
python scripts/validate_installation.py
```

### 3. Run Standalone Blind Demo
```bash
python scripts/run_demo.py
```

### 4. Launch ASTRA Interactive GUI / Desktop Application
```bash
python -m astra_gui.main
# or launch the CLI analysis tool:
python -m astra_cli.main analyze test_signals/signal_02_8psk_burst.wav --output outputs/analysis_report/
```

---

## 🔍 Problem Statement & Pain Points

In modern Electronic Support Measures (ESM), SIGINT, spectrum monitoring, and emergency communications:
- **Massive Ingestion of Blind RF Signals:** Intercepted transmissions arrive without metadata, framing descriptors, or protocol indicators.
- **Severe Channel Impairments:** Signals suffer from carrier frequency offsets (CFO), fractional timing offsets, multipath fading, phase noise, and low signal-to-noise ratios (SNR).
- **Compounded Search Combinatorics:** Manual analysis requires trial-and-error across modulation families, symbol rates, symbol timing, deinterleavers, FEC codes, and framing synchronizers-taking hours per capture.

### The ASTRA Solution
ASTRA automates this entire chain end-to-end using a **multi-hypothesis beam search architecture** coupled with **deep neural network classifiers** and **deterministic DSP/cryptographic validators**, recovering ground-truth digital payloads in milliseconds.

---

## 🏗️ 14-Stage Pipeline Architecture

```mermaid
flowchart TD
    A[Raw IQ / WAV Ingestion] --> B[Stage 1: Preprocessing & Normalization]
    B --> C[Stage 2: Spectral & Temporal Analysis]
    C --> D[Stage 3: Modulation Intelligence V2]
    C --> E[Stage 4: Symbol Rate / Baud Estimation V2]
    D --> F[Stage 5: Candidate Hypothesis Engine]
    E --> F
    F --> G[Stage 6: Multi-Stage Synchronization V2]
    G --> H[Stage 7: Canonical Demodulation & Ambiguity Expansion]
    H --> I[Stage 8: Deinterleaving Testing Engine]
    I --> J[Stage 9: FEC Testing Engine]
    J --> K[Stage 10: Multi-Evidence Validation Engine]
    K --> L[Stage 11: Constellation Topology & Quality]
    K --> M[Stage 12: Bitstream Intelligence]
    K --> N[Stage 13: Framing & Protocol Detection]
    N --> O[Stage 14: Final Payload Extraction]
```

Detailed architectural contracts, mathematical stage definitions, and candidate prune logic are documented in [ARCHITECTURE.md](ARCHITECTURE.md) and [docs/PIPELINE_FLOW.md](docs/PIPELINE_FLOW.md).

---

## 🤖 Models & Intelligence Engines

| Model / Engine | Architecture | Input Representation | Output Target | Production Role |
| :--- | :--- | :--- | :--- | :--- |
| **ResNet-1D V2** | 1D Deep Residual CNN | Normalized Temporal IQ (2,048 samples) | Logits over 10 Modulation Classes | Temporal modulation feature extraction |
| **Spectrogram CNN-2D V2** | 2D Convolutional Net | High-resolution STFT Spectrograms | Logits over 10 Modulation Classes | Time-frequency modulation texture analysis |
| **Symbol Rate Ranker** | Gradient Boosted Trees (XGBoost) | CAF, instantaneous freq & spectral peaks | Baud rate candidate confidence | Eliminates subharmonic & harmonic traps |
| **Pipeline Scorer** | Multi-Objective XGBoost | EVM, SNR, LLR, Synergies, CRC status | End-to-end candidate ranking | Ranks top recovered bitstreams |

*Note: In accordance with production guidelines, Random Forest and KNN are deprecated in favor of verified Deep Learning & Gradient Boosted Tree models.* Checkpoint details and SHA-256 hashes are cataloged in [models/model_manifest.json](models/model_manifest.json).

---

## 📊 Authoritative Verified Benchmark Results

The pipeline was comprehensively evaluated on a 1,050-capture blind benchmark spanning SNRs from $-5\text{ dB}$ to $+20\text{ dB}$:

| Evaluation Metric | High SNR ($>10\text{ dB}$) | Mid SNR ($0-10\text{ dB}$) | Low SNR ($<0\text{ dB}$) | Overall Master System |
| :--- | :---: | :---: | :---: | :---: |
| **Modulation Top-1** | 41.2% | 34.1% | 22.8% | **32.7%** |
| **Modulation Top-3** | 88.5% | 73.2% | 48.9% | **70.2%** |
| **Modulation Top-5 (Retention)** | **96.8%** | **91.4%** | 74.0% | **87.4%** |
| **Symbol Rate Top-3** | 71.4% | 56.8% | 35.0% | **54.4%** |
| **Synchronization Lock Rate** | 100.0% | 100.0% | 99.7% | **99.9%** |
| **Interleaver Recovery Rate** | 100.0% | 100.0% | 100.0% | **100.0%** |
| **FEC Code Recovery Rate** | 89.2% | 76.5% | 56.6% | **74.1%** |
| **Average Latency / Capture** | 482 ms | 535 ms | 596 ms | **537.7 ms** |

*For complete confusion matrices, per-modulation breakdowns, and SNR curves, see [RESULTS.md](RESULTS.md).*

---

## 📁 Repository Directory Structure

```
ASTRA/
├── README.md                      # Primary project overview & judge quick start
├── ARCHITECTURE.md                # 14-stage technical architecture & data contracts
├── TECH_STACK.md                  # Detailed technology stack & component mapping
├── RUNNING_ASTRA.md               # Complete execution manual (CLI, GUI, Benchmarks)
├── RESULTS.md                     # Authoritative master benchmark metrics
├── KNOWN_LIMITATIONS.md           # Physical & algorithmic boundary conditions
├── FUTURE_WORK.md                 # Roadmap for hardware SDR & enhanced DSP
├── LICENSE                        # MIT License
├── requirements.txt               # Pinned runtime dependencies
├── pyproject.toml                 # Packaging specification
│
├── astra_candidate_engine/        # Stage 5: Candidate Hypothesis Generator & Beam Pruner
├── astra_cli/                     # Command-line interface
├── astra_config/                  # System configs & modulation schemas
├── astra_constellation/           # Constellation topological analyzers
├── astra_demodulation/            # Stage 7: Slicers & soft LLR computers
├── astra_explainability/          # Lineage tracing & decision report generators
├── astra_fec/                     # Stage 9: Vectorized Viterbi, RS & LDPC decoders
├── astra_fusion/                  # Neural network decision fusion engine
├── astra_gui/                     # PySide6 desktop GUI & 3D visualization world
├── astra_interleaver/             # Stage 8: Blind deinterleaving solvers
├── astra_modulation_2d/           # 2D Spectrogram CNN feature extractors
├── astra_modulation_v2/           # 1D Temporal ResNet deep learning models
├── astra_payload_explorer/        # Stage 14: Bitstream carver & payload visualizer
├── astra_pipeline_scorer/         # Candidate beam scorer
├── astra_symbol_rate/             # Stage 4: Cyclostationary baud rate estimation
├── astra_synchronization/         # Stage 6: CFO, Matched filter, Gardner & Costas
├── astra_synthetic/               # Realistic RF signal synthesizer
├── astra_validation/              # Stage 10: Multi-evidence CRC & syndrome validator
│
├── checkpoints/                   # Pretrained model weights
├── configs/                       # System configuration YAML files
├── docs/                          # Comprehensive technical documentation & compliance audits
├── models/                        # Centralized model registry (manifest)
├── scripts/                       # Benchmark runners, demo scripts & validators
├── test_signals/                  # Sample demonstration signals
└── tests/                         # Pytest unit & integration test suite
```

---

## 📑 Core Documentation Links

- **System Architecture:** [ARCHITECTURE.md](ARCHITECTURE.md)
- **Technology Stack:** [TECH_STACK.md](TECH_STACK.md)
- **Step-by-Step Execution Guide:** [RUNNING_ASTRA.md](RUNNING_ASTRA.md)
- **Verified Benchmark Results:** [RESULTS.md](RESULTS.md)
- **Problem Statement Compliance Report:** [docs/COMPLIANCE_REPORT.md](docs/COMPLIANCE_REPORT.md)
- **Requirement Traceability Matrix:** [docs/REQUIREMENTS.md](docs/REQUIREMENTS.md)
- **Pipeline Dataflow Diagrams:** [docs/PIPELINE_FLOW.md](docs/PIPELINE_FLOW.md)
- **Known Limitations:** [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md)
- **Future Roadmap:** [FUTURE_WORK.md](FUTURE_WORK.md)

---

## ⚖️ License & Attribution

ASTRA is released under the [MIT License](LICENSE). Built for automated signal intelligence, SDR research, and autonomous communications triage.
