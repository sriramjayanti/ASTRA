# ASTRA — Phase 2 Current-State Architecture Audit

**Audit Date:** 2026-12-18  
**Repository:** `https://github.com/sriramjayanti/ASTRA`  
**Local Workspace:** `c:\Users\srira\Downloads\ASTRA_SIH`  
**Git State:** Branch `master`, Commit `52e76dc` (tag `phase-2` anchored at `52e76dc`)  
**Status:** Verified against live files, checkpoints, and test execution (no source code modified).

---

## 1. Verified Hardware & Software Environment

| Dimension | Verified State | Evidence / Notes |
|---|---|---|
| **Operating System** | `Windows-10-10.0.26300-SP0` | Verified via `platform.platform()` |
| **Python Runtime** | `Python 3.10.11` (`.venv\Scripts\python.exe`) | Verified via `sys.version` |
| **CPU** | 12 logical processors | Verified via `os.cpu_count()` |
| **GPU / CUDA** | `PyTorch 2.6.0+cu124`, CUDA `True` (`NVIDIA GeForce RTX 3050 A Laptop GPU`) | Verified via `torch.cuda.is_available()` (corrects older diagnostic notes that reported CPU-only PyTorch) |
| **Installed Phase-2 Core Libs** | `PySide6` (True), `jinja2` (True), `matplotlib` (True), `torch`, `xgboost`, `scikit-learn`, `scipy`, `numpy`, `pytest` | Verified via `importlib.util.find_spec` |
| **Missing Phase-2 Libs** | `reportlab`, `fastapi`, `uvicorn`, `slowapi`, `pyjwt`, `bcrypt`, `rtlsdr` (`pyrtlsdr`), `pytest_cov`, `sigmf`, `psutil` | Not installed in `.venv`; required for Phase-2 R1, R3, R4, NFR |
| **Test Suite Status** | `pytest -q` (`tests/`, `astra_gui/tests/`): **25 passed in 51.89s**; `pytest astra_synthetic/tests -q`: **196 passed in 17.57s** | Verified on `52e76dc` |

---

## 2. Actual Execution Path (Raw IQ → Final Output)

Executed identically by `astra_cli/analyze.py::run_full_pipeline()` and `astra_gui/src/app/pipeline_controller.py`:

1. **Ingestion (`load_iq_file`)**: Supports `.iq`/`.bin` (complex64/float32), `.npy`, stereo/mono `.wav` (Hilbert transform for mono), and `.sigmf-data`/`.sigmf-meta`.
2. **Preprocessing**: DC removal (`iq - mean`), unit-RMS normalization, and **slice truncation to `iq_norm[:32768]`** (critical limitation for 1-second 1 MS/s captures).
3. **RF Family & Channel Quality (`astra_random_forest`)**: `RandomForestSupportEngine.predict_family()` + `predict_quality()` on `iq_proc[:4096]`.
4. **Modulation AI Fusion (`astra_fusion`)**: `ASTRAFusionEngine` runs `ResNet1DV2` (`[2, 2048]`) + `SpectrogramCNN2DV2` (`[1, 128, 128]`) + `LearnedFusionMLP` (`checkpoints/astra_learned_fusion.pt`) + `apply_statistical_prior_gating()` + RF family probability boost.
5. **Symbol Rate Estimation (`astra_symbol_rate`)**: `SymbolRateEstimator.estimate()` combines IF, cyclostationary, and spectral features with `checkpoints/symbol_rate_ranker.joblib` (XGBoost).
6. **Candidate Engine (`astra_candidate_engine`)**: `CandidateHypothesisEngine.generate()` forms `modulation × baud` beam (widening `top_k` when `degraded_channel=True`) and prunes `SPS < 1.4`.
7. **Sync & Demod (`astra_synchronization`, `astra_demodulation`)**: `SynchronizationEngine` + `DemodulationEngine` produce hard bits, soft LLRs, and phase-ambiguity variants; `AdaptiveSyncDemodOptimizer` runs once per candidate as fallback on failed dense PSK/QAM.
8. **Channel Decoding & Validation (`astra_interleaver`, `astra_fec`, `astra_validation`)**: `InterleaverTestingEngine` -> `FECTestingEngine` (Viterbi/RS/LDPC) -> `ValidationEngine` (CRC/sync/syndrome).
9. **Cross-Stage Ranking (`astra_pipeline_scorer`)**: 105-feature `PipelineScoringEngine` (`checkpoints/pipeline_scorer_xgb/`) ranks evaluated candidate trajectories.
10. **Constellation & Bitstream (`astra_constellation`, `astra_bitstream_intelligence`, `astra_bitstream_transformer`)**: Unsupervised clustering (`ConstellationAnalyzer`) + entropy/autocorrelation + `BitstreamStructureModel` (`checkpoints/bitstream_transformer/best_model.pth`).
11. **Payload & Explainability (`astra_payload_explorer`, `astra_explainability`)**: `HeaderPayloadExplorer.explore()` + `ExplainabilityEngine.explain()`.

---

## 3. Component Classification Audit

Status taxonomy: **1** Existing and verified, **2** Existing and functional but incomplete, **3** Existing but disconnected, **4** Existing but unverified, **5** Existing but defective, **6** Missing and mandatory, **7** Optional enhancement, **8** Future scope.

| Module / Component | Actual File Path | Entry Point | Purpose | Classification | Key Limitations / Required Work |
|---|---|---|---|---|---|
| **CLI & Core Pipeline** | `astra_cli/analyze.py` | `run_full_pipeline()` | Orchestrates Stages 1–14 + Explainability | **2. Functional but incomplete** | Truncates input at `[:32768]`; synchronous only (no Rapid Triage `<=10s` split); 1s @ 1 MS/s CPU latency too slow |
| **Desktop GUI** | `astra_gui/src/app/main_window.py`, `pipeline_controller.py` | `MainWindow`, `PipelineController` | PySide6 + PyQtGraph 3D workstation | **2. Functional but incomplete** | English-only; no Telugu/Hindi i18n, TTS, 5-step onboarding, or `closeEvent` worker cleanup |
| **Modulation Fusion** | `astra_fusion/src/inference.py` | `ASTRAFusionEngine` | 1D+2D+LearnedFusion+Cumulant gating | **5. Existing but defective (under-trained)** | True blind Top-1 is `17.14%` (verification) / `33.7%` (final) and noise FPR is `74.0%` due to 150/class V3 training |
| **Modulation Models V2** | `astra_modulation_v2/` | `ResNet1DV2`, `SpectrogramCNN2DV2` | 16-class neural classifiers | **2. Functional but incomplete** | Stale `11-class` docstrings in `class_schema.py`; `OQPSK` aliased to `MSK` |
| **Symbol Rate** | `astra_symbol_rate/src/inference.py` | `SymbolRateEstimator` | Cyclostationary + IF + XGBoost ranker | **5. Existing but defective (accuracy/latency)** | Blind Top-1 is `2.86%` (verification) / `18.8%` (final); `instantaneous_frequency.py` dominates CPU latency |
| **Random Forest Support** | `astra_random_forest/src/inference.py` | `RandomForestSupportEngine` | Family + channel-quality classifier | **2. Functional but incomplete** | `joblib` `n_jobs=-1` adds ~180 ms/capture thread overhead on single-sample inference |
| **Candidate Engine** | `astra_candidate_engine/src/inference.py` | `CandidateHypothesisEngine` | Top-K mod × baud beam | **1. Existing and verified** | Needs shared `AnalysisJob` / `CandidateRecord` schema for Two-Path Triage vs Recovery |
| **Synchronization** | `astra_synchronization/src/inference.py` | `SynchronizationEngine`, `AdaptiveSyncDemodOptimizer` | CFO, timing, phase recovery | **2. Functional but incomplete** | `4-ASK`/`8-ASK`/`OOK` lack dedicated amplitude AGC; `OQPSK` routed to FSK; no Doppler-rate tracking |
| **Demodulation** | `astra_demodulation/src/inference.py` | `DemodulationEngine` | Hard bits, soft LLRs, phase variants | **1. Existing and verified** | `GMSK`/`OQPSK` share `MSK`/`QPSK` paths instead of dedicated offset/differential demodulators |
| **Constellation** | `astra_constellation/src/inference.py` | `ConstellationAnalyzer` | Unsupervised K-Means/DBSCAN metrics | **1. Existing and verified** | — |
| **Interleaver & FEC** | `astra_interleaver/`, `astra_fec/` | `InterleaverTestingEngine`, `FECTestingEngine` | Blind deinterleave + Viterbi/RS/LDPC | **2. Functional but incomplete** | Pure-Python Viterbi inner loop is CPU-heavy; true blind FEC match is `0.0%` due to upstream baud/mod errors |
| **Validation** | `astra_validation/src/inference.py` | `ValidationEngine` | CRC-16/32/CCITT & syndrome checks | **1. Existing and verified** | Blind validation pass is `0.0%` on current baseline due to upstream framing/baud errors |
| **Pipeline Scorer** | `astra_pipeline_scorer/src/inference.py` | `PipelineScoringEngine` | 105-feature XGBoost trajectory ranker | **1. Existing and verified** | Needs retraining on blind 16-class trajectories |
| **Bitstream Intelligence & Transformer** | `astra_bitstream_intelligence/`, `astra_bitstream_transformer/` | `BitstreamIntelligenceEngine`, `BitstreamStructureModel` | Entropy + 1D CNN/Transformer framing | **1. Existing and verified** | Macro-F1 `0.7965` on synthetic framed streams; not yet validated on real OTA protocols |
| **Payload & Explainability** | `astra_payload_explorer/`, `astra_explainability/` | `HeaderPayloadExplorer`, `ExplainabilityEngine` | Protocol framing + candidate reasoning | **1. Existing and verified** | No PDF/HTML/SigMF export hooks exposed yet |
| **Synthetic Factory** | `astra_synthetic/` | `orchestration`, 8 engines | Full-chain IQ + ground truth generator | **1. Existing and verified** | Missing profiles for `16PSK`, `32QAM`, `4-ASK`, `8-ASK`, `OOK` in `BUILTIN_MODULATION_PROFILES` |
| **True Blind Benchmark** | `scripts/run_true_blind_benchmark.py` | `evaluate_*` | Zero-oracle benchmark | **1. Existing and verified** | Needs SNR-binned `0–20 dB` sweep & Top-1 vs Top-K curve plotting for R2 |
| **Legacy Benchmark** | `scripts/benchmark_end_to_end_astra.py` | `main()` | Historical `RESULTS.md` runner | **5. Existing but defective (oracle leakage)** | Injects `gt_mod`, `gt_baud`, `gt_mod_bits` in Stages 6–9; do not use for blind claims |
| **Live SDR & Burst Detection** | *(none)* | — | RTL-SDR/SoapySDR + OTA replay + energy burst queue | **6. Missing and mandatory** | Required for **R1** (10 marks) |
| **FastAPI RBAC, Auth & Audit** | *(none)* | — | REST API, JWT/Argon2id, 403/429, audit log | **6. Missing and mandatory** | Required for **R4** (7 marks) & shared backend |
| **SQLite Shared Results DB** | *(none)* | — | Persistent captures, bursts, jobs, results | **6. Missing and mandatory** | Required for Two-Path architecture & R3/R4 |
| **PDF/HTML/SigMF Reporting** | *(none)* | — | Jinja2/ReportLab + 50-capture batch + SigMF | **6. Missing and mandatory** | Required for **R3** (7 marks) |
| **Web/Mobile 360px + i18n/TTS** | *(none)* | — | Responsive 360px UI, `en`/`te`/`hi`, `te-IN` TTS, onboarding | **6. Missing and mandatory** | Required for **R5** (5 marks) |
