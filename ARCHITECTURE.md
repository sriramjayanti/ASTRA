# ASTRA — System Architecture (`HWA26-WM33`)

Back to [`README.md`](README.md) · Deep dives: [`docs/architecture/HLD.md`](docs/architecture/HLD.md) · [`docs/architecture/LLD.md`](docs/architecture/LLD.md) · [`docs/PIPELINE_FLOW.md`](docs/PIPELINE_FLOW.md)

![ASTRA Architecture](docs/final/diagrams/architecture.svg)

## 1. System Context & Design Principles

ASTRA is a modular, local-first monolith designed for offline-capable, receive-only RF signal analysis. All input sources share a common DSP, AI, candidate-beam, recovery, validation, and reporting core.

- **No hardcoded secrets:** R4 authentication loads `ASTRA_JWT_SECRET`, `ASTRA_ANALYST_PASSWORD`, and `ASTRA_ADMIN_PASSWORD` from `.env` (gitignored).
- **Evidence-first validation:** `CRC_PASS` is emitted only after a real CRC-16-CCITT match.
- **Separation of logical layers vs. models:** Logical stages (ingestion → DSP → AI → candidate beam → sync/demod → FEC → frame/CRC → payload → reporting) are distinct from individual ML model output dimensions (`16`-class output head vs. `10` locked benchmark classes).

## 2. Authoritative Layer Map (From Code)

| Layer | Key Packages / Files | Responsibility |
|---|---|---|
| Input & Acquisition | `phase2/sources/kiwisdr_client.py`, `phase2/sources/ota_sigmf_source.py`, `astra_cli/analyze.py` | Load `.iq`, `.wav`, `.npy`, `.bin`, `.sigmf-data/.meta`, or live KiwiSDR `wss://` |
| Security Gate | `phase2/api/server.py`, `phase2/security/{auth,rate_limit,audit_log}.py` | HS256 JWT, bcrypt, RBAC (403), Pydantic (422), rate limit (429), JSONL audit |
| Streaming & Burst Gate | `phase2/streaming/{ring_buffer,burst_queue}.py`, `astra_gui/src/widgets/r1_triage_tab.py` | Energy burst detection (`+8 dB`, hold 2 chunks), `queue.Queue`, 100-burst cap |
| DSP Preprocessing | `astra_symbol_rate/src/preprocessing.py`, `astra_modulation_v2/dataset_builder.py` | DC removal, RMS norm, FFT/STFT/Welch PSD, SNR/CFO estimation |
| Path A — AI & Baud | `astra_modulation_v2/`, `astra_fusion/`, `astra_symbol_rate/` | `ResNet1DV2` (`0.65`) + `SpectrogramCNN2DV2` (`0.35`) + XGBoost baud ranker |
| Path B — Recovery Beam | `phase2/mentor_demo/r2_benchmark.py`, `phase2/receiver/recovery_pipeline.py`, `astra_candidate_engine/` | Bounded `K=48` `(mod, baud)` beam, sync, demod, soft LLRs, FEC |
| Validation & Structure | `astra_validation/src/crc.py`, `astra_bitstream_transformer/`, `astra_payload_explorer/` | CRC-16-CCITT check; CNN-Transformer fallback (`Estimated (Unverified)`) |
| Protocol Plugins & Channelizer | `astra_protocols/{channelizer,blind_chain,cw_morse,rtty,psk31,afsk_ascii,pocsag,ax25}.py` | Wideband auto-channelization (`uint8`/`int16`/`int32` WAV), 6 protocol plugins, blind interleaver & FEC ID |
| Explainability & UI | `astra_explainability/`, `astra_gui/src/widgets/{r1..r4}_*.py`, `astra_gui/src/core/{i18n,voice}.py` | PySide6 login-first workstation, EN/TE/HI, TTS/chime, 360 px cards, 5-step tour |
| Reporting & Interop | `phase2/reporting/{report_generator,batch_runner,sigmf_export}.py` | HTML, ReportLab PDF, Batch-50 CSV/JSON/HTML, SigMF v1.2 export/reopen |

## 3. Operational vs. Offline / Bypassed Components

| Component | Status | Notes |
|---|---|---|
| `ResNet1DV2` + `SpectrogramCNN2DV2` + `weighted_probability` | **Operational** | Active in R1, R2, R3, Workstation (`0.65` / `0.35`) |
| `XGBoostSymbolRateRanker` | **Operational** | Active in Path A & Path B baud ranking |
| `ASTRABitstreamCNNTransformer` (`best_model.pt`) | **Operational (fallback)** | Produces `Estimated (Unverified)` regions on unframed OTA |
| `LearnedFusionMLP` (`astra_learned_fusion.pt`) | **Bypassed** | `43.33%` val accuracy; `fusion_config.yaml` uses `weighted_probability` |
| `pipeline_scorer_xgb` + `calibrator.joblib` | **Offline artifact** | Trained on 42,000 samples; not wired into primary CLI heuristic ranker |
| `RandomForestSupportEngine` | **Partial / Offline** | `family_model` maps `FSK`/`PSK`/`QAM`/`UNKNOWN` (missing `ASK`/`32QAM`) |
| `astra_constellation` | **Standalone utility** | Unsupervised K-Means/DBSCAN clustering |
