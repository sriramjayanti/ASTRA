# ASTRA — Phase 2 Architecture Freeze Report

**Freeze Baseline:** `master @ 52e76dc` (tag `phase-2`)  
**Official Evaluation Target:** HackWithAditya 2026 Phase-2 Requirements (**42 Marks**: R1=10, R2=9, R3=7, R4=7, R5=5, NFR=4).

---

## 1. Consolidated 25-Point Architecture Freeze Answers

1. **What has ASTRA already implemented?** A 14-stage blind RF pipeline (`astra_cli/analyze.py`, `astra_gui/`), 8-engine synthetic data factory (`astra_synthetic/`), 16-class neural/RF/XGBoost models, Bitstream Transformer, Explainability engine, and a zero-oracle blind benchmark runner (`scripts/run_true_blind_benchmark.py`).
2. **Which components are working?** Ingestion (`load_iq_file`), Candidate Engine, Demodulation mappings, Constellation Analyzer, Validation (`_CRC_TABLE_CACHE`), Vectorized Viterbi FEC, Pipeline Scorer, Bitstream Intelligence & Transformer (`0.7965` Macro-F1), Payload Explorer, Explainability, and `25 + 196` unit/GUI/synthetic tests.
3. **Which components are incomplete?** `astra_cli/analyze.py` (truncates at `[:32768]`, synchronous only), `astra_gui/` (English-only, no `closeEvent` cleanup), `astra_synchronization` (missing ASK AGC & `OQPSK` linear Q-offset sync), `astra_synthetic/modulation` (missing `16PSK`, `32QAM`, `4-ASK`, `8-ASK`, `OOK` profiles).
4. **Which components are disconnected?** `ASTRA_Modulation_Model_Starter/` fallback dead code; `models/model_manifest.json` lacks `astra_learned_fusion.pt` and `bitstream_transformer/best_model.pth`.
5. **Which components are defective?**
   - `scripts/benchmark_end_to_end_astra.py` (oracle contamination in Stages 6–9).
   - Current blind Top-1 accuracy (`17.14%` verification / `33.7%` final) & `74.0%` noise FPR due to 150/class V3 training, single-window `[:2048]` slicing, and missing OOD gate.
   - `SymbolRateEstimator` (`2.86%–18.8%` blind Top-1) & CPU bottleneck in `instantaneous_frequency.py`.
   - `OQPSK` aliased to `MSK` (FSK) instead of linear PSK.
6. **Which existing modules can be reused?** All `astra_*` inference engines, `astra_synthetic/` 8 engines, `astra_gui/` 3D workstation, and `scripts/run_true_blind_benchmark.py`.
7. **Which new components are mandatory?** `phase2/sources/` (RTL-SDR + OTA replay), `phase2/streaming/` & `phase2/bursts/`, `phase2/triage/` (Path A), `phase2/modulation_registry/`, `phase2/api/` (FastAPI), `phase2/auth/` & `phase2/security/` (Argon2id/JWT/RBAC/429/audit), `phase2/storage/` (SQLite WAL), `phase2/reporting/` (Jinja2+ReportLab+SigMF), `phase2/web/` + `phase2/locales/` (`en`/`te`/`hi`, 360px, TTS, onboarding), and `phase2/benchmark/`.
8. **Final authoritative architecture:** Single modular local monolith wrapping `astra_*` engines, split into **Path A (Rapid Triage `<=10s`)** and **Path B (Full Recovery)**, backed by SQLite WAL + protected filesystem, serving Desktop, 360px Mobile, Reports, and Benchmark UIs. (See [FINAL_ARCHITECTURE.svg](./FINAL_ARCHITECTURE.svg).)
9. **Final technology stack:** Python 3.10.11, NumPy/SciPy, `pyrtlsdr`/SoapySDR, PyTorch/XGBoost/sklearn, FastAPI/Uvicorn/SlowAPI, SQLite WAL, Argon2id/PyJWT, PySide6/PyQtGraph, Vanilla 360px HTML/CSS/JS + Web Speech API, Jinja2/ReportLab/Matplotlib/SigMF, `pytest`/`pytest-cov`.
10. **Authoritative pipeline stage map:** 5 logical layers covering **14 canonical stages** (Stage 0 Burst Detection + Stages 1–14), reconciling all 42 DSP/ML/recovery responsibilities.
11. **What modulation capabilities actually exist?** 15 trained modulations + `UNKNOWN` in `ResNet1DV2`/`SpecCNN2DV2`/`LearnedFusionMLP`; 15 demodulated schemes; **10 modulations** with full L1–L6 synthetic + recovery support (`2-FSK, 4-FSK, BPSK, QPSK, 8PSK, DQPSK, MSK, 16QAM, 64QAM, 256QAM`).
12. **Which modulation schemes support complete recovery?** Those 10 L1–L6 schemes once L7 blind CRC recovery is verified in Milestone M5/M6.
13. **Current model limitations:** Trained on only 150 captures/class (`ASTRA_MODULATION_V3_AUGMENTED`), single-window `[:2048]` inference, uncalibrated temperatures, and no OOD entropy gate (`74%` noise FPR).
14. **Final candidate engine design:** Adaptive `beam_width` (`1` clean, `3–5` degraded), `SPS >= 1.4` pruning, early stop on `crc_passed == True`, ranked by `PipelineScoringEngine` with transparent CRC-first fallback and explicit `rejection_reason` logging.
15. **How will Rapid Triage meet `<= 10s`?** Vectorized burst detection (`~100ms`), Welch PSD/OBW/SNR/CFO (`~120ms`), 3–5 burst-window AI fusion + `RF(n_jobs=1)` (`~450ms`), decimated baud search (`~250ms`) -> **~1.1s proposed budget** before Path B starts.
16. **How will complete recovery be validated?** Strict `crc_passed == True` + sync/syndrome confirmation -> `VALIDATED`; otherwise `PARTIAL` or `UNVERIFIED` (never masked as verified).
17. **How will blind benchmark integrity be guaranteed?** Three-way isolation (`generator`, `runner`, `evaluator`); inference receives only `(iq, sample_rate_hz)` with anonymous IDs; identical captures evaluated in `top_k=1` vs `top_k=3`.
18. **How will desktop and mobile share results?** Both read/write through FastAPI + SQLite WAL (`data/astra_phase2.db`) and SSE job events.
19. **How will security be enforced?** Argon2id passwords, `.env` JWT secret, `analyst`/`admin` RBAC (`403`), Pydantic + magic-byte upload checks (`50 MB` cap), `slowapi` (`429`), masked errors, append-only `audit_logs`.
20. **How will performance be measured?** Dedicated `scripts/benchmark_cpu_1msps.py` timing `1,000,000` samples on `device="cpu"` (`< 30.0s` required).
21. **Highest technical risks:** (1) Closing R2 blind accuracy/CRC gap (`0% -> >=80%`), (2) CPU `<30s` on `1M` samples without silent truncation, (3) Hall SDR RF noise (mitigated by OTA replay fallback).
22. **Which requirements are currently satisfied?** Core 14-stage inference modules exist and `25 + 196` tests pass; **none** of R1–R5 or NFR are fully satisfied end-to-end yet.
23. **Which evaluation marks remain at risk?** All 42 Phase-2 marks depend on executing Milestones M1–M10, with **R2 (9 pts)** and **R1 (10 pts)** highest priority for MC-2.
24. **What must be implemented first?** **M1** (install missing Phase-2 libs + CPU `<30s` burst-windowed path) and **M2** (Modulation Registry + SQLite + Manifest SHA-256) -> immediately followed by **M3–M5** (SDR/Triage + R2 accuracy/CRC fixes for MC-2).
25. **What should be deferred until after the hackathon?** Microservices, PostgreSQL, live TX/SDR transmit, new 16-class `16PSK`/`32QAM`/`4-ASK`/`8-ASK` synthetic generators (unless time remains after M10), and LEO Doppler-rate tracking.

---

## 2. Final Architecture Readiness Table

| Architecture Component | Existing Status | Proposed Decision | Reason | Dependencies | Priority | Verification Status | Remaining Work |
|---|---|---|---|---|---|---|---|
| `astra_cli/analyze.py` (`run_full_pipeline`) | Functional | **REQUIRES MODIFICATION** | Split Path A (`<=10s`) / Path B; remove `[:32768]` truncation | `phase2/bursts`, `phase2/triage` | **P0** | Verified on 20k | Add burst-windowed entry & Path A hook |
| `astra_fusion` & `astra_modulation_v2` | Defective blind Top-1 | **REQUIRES MODIFICATION** | `17–34%` Top-1, `74%` noise FPR; `OQPSK`->`MSK` alias | Multi-window + OOD gate + M5 retrain | **P0** | Blind-measured | Multi-window fusion, OOD gate, `OQPSK` fix, retrain |
| `astra_symbol_rate` | Defective Top-1 & slow IF | **REQUIRES MODIFICATION** | `2.86–18.8%` Top-1; `586ms` IF loop | Decimation + vectorization | **P0** | Profiled | Vectorize IF, recalibrate ranker |
| `astra_random_forest` | Functional (`joblib` slow) | **REQUIRES MODIFICATION** | `180ms` thread spawn overhead | `n_jobs=1` at inference | **P0** | Profiled | Force single-thread inference |
| `astra_fec` & `astra_validation` | Functional (optimized) | **APPROVED FOR REUSE** | Vectorized Viterbi & cached CRC tables ready | Upstream sync/demod | **P0** | Verified | Verify L7 CRC pass in M5/M6 |
| `astra_candidate_engine`, `astra_demodulation`, `astra_constellation`, `astra_pipeline_scorer`, `astra_bitstream_transformer`, `astra_payload_explorer`, `astra_explainability` | Functional | **APPROVED FOR REUSE** | All wired and tested | `phase2/receiver` adapter | **P0** | Verified | Wrap in `phase2/receiver/` |
| `astra_synthetic` (8 engines) | Functional (196 tests) | **APPROVED FOR REUSE** | Ready for 330-capture R2 benchmark | `ModulationRegistry` | **P0** | Verified | Add `phase2/benchmark/` wrapper |
| `astra_gui` (PySide6) | Incomplete | **REQUIRES MODIFICATION** | Missing `en`/`te`/`hi`, TTS, onboarding, `closeEvent` | `phase2/locales`, API | **P1** | 12/12 GUI tests | Add i18n, onboarding, `closeEvent` |
| `phase2/sources`, `streaming`, `bursts`, `triage` | Missing | **REQUIRES NEW IMPLEMENTATION** | Mandatory for R1 (10 pts) & NFR `<30s` | `pyrtlsdr`, NumPy/SciPy | **P1** | Not built | Implement M3–M4 |
| `phase2/api`, `auth`, `security`, `storage` | Missing | **REQUIRES NEW IMPLEMENTATION** | Mandatory for R4 (7 pts) & shared DB | `fastapi`, `argon2-cffi`, `slowapi` | **P1** | Not built | Implement M2, M7 |
| `phase2/reporting` (HTML/PDF/SigMF) | Missing | **REQUIRES NEW IMPLEMENTATION** | Mandatory for R3 (7 pts) | `jinja2`, `reportlab`, `matplotlib` | **P1** | Not built | Implement M8 |
| `phase2/web` + `locales` (360px + `te`/`hi`) | Missing | **REQUIRES NEW IMPLEMENTATION** | Mandatory for R5 (5 pts) & Lighthouse >=90 | FastAPI static, Web Speech | **P1** | Not built | Implement M9 |
| `scripts/benchmark_end_to_end_astra.py` | Oracle-contaminated | **REJECTED (for blind claims)** | Injects `gt_mod`/`gt_baud`/`gt_mod_bits` | Replaced by `phase2/benchmark` | **P0** | Audited | Keep isolated/deprecated |
| Microservices / Cloud DB / TX SDR | Not present | **DEFERRED** | Violates 48h local monolith & receive-only rules | — | **P3** | — | Post-hackathon |
