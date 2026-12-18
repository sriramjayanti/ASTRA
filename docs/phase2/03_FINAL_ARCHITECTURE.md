# ASTRA — Phase 2 Final System Architecture

**Status:** ARCHITECTURE FREEZE BASELINE (PROPOSED)  
**Design Principle:** Single shared modular-monolith processing engine (`astra_*` + `phase2/`) serving all input sources and all four output interfaces via a shared SQLite + protected filesystem store.

---

## 1. High-Level Architecture Overview

ASTRA preserves the baseline dataflow from the Phase-2 architecture diagram while introducing **two explicit architectural corrections** identified during the repository audit:

1. **Direct Shared Engine Invocation (No Duplicate Inference):** `phase2/receiver/` wraps the existing `astra_cli/analyze.py` / `astra_*` sub-engines via clean adapters—never duplicating ResNet1D, SpectrogramCNN2D, SymbolRateEstimator, Sync, Demod, Interleaver, FEC, or Validation logic.
2. **Windowed / Burst-Segmented Full-Capture Accounting:** The existing `iq_norm[:32768]` truncation in `astra_cli/analyze.py` is replaced in `phase2/` by **adaptive burst segmentation + sliding-window triage**, ensuring a 1-second capture at 1 MS/s (1,000,000 samples) is scanned in full rather than silently discarding 96.7% of the signal.

---

## 2. Logical Architecture Layers

```text
                       [ INPUT SOURCES ]
        Live SDR (RTL-SDR/SoapySDR) | Recorded OTA | IQ/WAV/SigMF
                               ↓
                    [ Secure FastAPI Service ]
          (Argon2id + JWT RBAC + SlowAPI 429 + Audit Log)
                               ↓
              [ Streaming & Burst Detection Layer ]
         (Ring Buffer -> Bounded Queue -> Energy/SNR Trigger)
                               ↓
                    [ DSP Preprocessing Layer ]
         (DC Removal -> Unit-RMS Norm -> Decimation/Filtering -> PSD/FFT)
                               ↓
           ┌───────────────────┴───────────────────┐
           ↓                                       ↓
 [ AI Modulation Intelligence ]          [ Symbol Rate Estimation ]
 (ResNet1D + SpecCNN2D + LearnedFusion   (Cyclostationary + IF +
  + Cumulant Gating + RF Support)         XGBoost Symbol-Rate Ranker)
           └───────────────────┬───────────────────┘
                               ↓
                      [ Candidate Engine ]
            (Adaptive Top-K Mod × Baud Beam, SPS >= 1.4)
                               ↓
           ┌───────────────────┴───────────────────┐
           ↓                                       ↓
    [ PATH A: Rapid Triage ]             [ PATH B: Full Recovery ]
    (<= 10s/burst: Mod, Baud,            (Sync & Demod -> Deinterleave & FEC
     CFO, SNR, BW, Quality,               -> CRC & Frame Validation ->
     Preliminary Candidates)              XGBoost Candidate Ranking ->
                                          Bitstream Transformer & Payload)
           └───────────────────┬───────────────────┘
                               ↓
                  [ Shared Results Database ]
               (SQLite Metadata + Protected Artifacts)
                               ↓
     ┌─────────────────┬───────────────┬─────────────────┐
     ↓                 ↓               ↓                 ↓
[ Desktop ]       [ Mobile ]      [ Analyst ]       [ Benchmark ]
Workstation       Interface        Reports           Dashboard
(PySide6 +       (360px HTML/    (Jinja2 HTML/     (Fixed-Seed
 PyQtGraph)       CSS/JS + TTS)   PDF + SigMF)      SNR & Beam UI)
```

---

## 3. Authoritative Pipeline Stage Reconciliation (14 Stages vs. 42 Responsibilities)

Historical documentation alternates between 14, 15, and 16 stage descriptions. The authoritative Phase-2 logical stage map preserves **14 canonical signal-processing stages** grouped under **5 architectural layers**, mapping all 42 processing responsibilities cleanly:

| Layer | Canonical Stage | Responsibilities Covered | Execution Path |
|---|---|---|---|
| **Layer 1: Acquisition & Framing** | **Stage 0: Streaming & Burst Detection** | Acquisition, format detection, metadata, ring buffer, burst detection, segmentation | Shared (Pre-Path) |
| **Layer 2: Conditioning & Triage** | **Stage 1: DSP Preprocessing** | DC offset, RMS normalization, filtering, resampling | Path A & B |
| | **Stage 2: Spectral & Channel Estimation** | FFT, Welch PSD, spectrogram, OBW, noise floor, SNR, coarse CFO | Path A (<=10s) |
| | **Stage 3: AI Modulation Intelligence** | Feature extraction, ResNet1D, SpecCNN2D, LearnedFusion, cumulant gating, RF support | Path A |
| | **Stage 4: Symbol Rate & Constellation** | Cyclostationary + IF + XGBoost baud ranking, unsupervised constellation metrics | Path A |
| | **Stage 5: Candidate Hypothesis Engine** | Mod × baud beam generation, pruning, adaptive Top-K prioritization | Path A -> Path B |
| **Layer 3: Physical Recovery** | **Stage 6: Synchronization** | Fine CFO, Gardner timing, Costas/DD-PLL phase recovery, RL fallback | Path B |
| | **Stage 7: Demodulation & Soft LLRs** | Hard bits, soft LLRs, phase-ambiguity variants | Path B |
| **Layer 4: Coding & Validation** | **Stage 8: Deinterleaving** | Block, Convolutional, Diagonal, PRBS blind discovery | Path B |
| | **Stage 9: FEC Decoding** | Viterbi, Reed-Solomon, Concatenated, LDPC | Path B |
| | **Stage 10: Frame & CRC Validation** | Sync word, CRC-16/32/CCITT, syndrome checks | Path B |
| **Layer 5: Ranking & Intelligence** | **Stage 11: Evidence-Based Ranking** | 105-feature XGBoost `PipelineScoringEngine` / transparent fallback | Path B |
| | **Stage 12: Bitstream Intelligence** | Shannon entropy, FFT autocorrelation, frame period | Path B |
| | **Stage 13: Bitstream Structure Transformer** | `BitstreamStructureModel` (`SYNC`, `HEADER`, `PAYLOAD`, `CRC`) | Path B |
| | **Stage 14: Payload, Explainability & Export** | Protocol framing, candidate rejection reasoning, DB persistence, HTML/PDF/SigMF | Path B |

---

## 4. Architectural Corrections Over Baseline

1. **Correction 1 — Dedicated Two-Path Split:** Currently `run_full_pipeline()` blocks until Stage 14 completes. Phase 2 emits a **Path A `TriageResult`** immediately after Stage 5 (`<= 10s`), then runs Stages 6–14 asynchronously in **Path B**.
2. **Correction 2 — Central Modulation Capability Registry:** Decouples UI/benchmark eligibility from neural network output indices (`16` classes), distinguishing **Level 2 (Classification)** from **Level 7 (End-to-End Validated Recovery)**.
3. **Correction 3 — Shared Results Database (SQLite):** Replaces ephemeral in-memory dicts and ad-hoc JSON files with transactional job lifecycle tracking (`QUEUED -> TRIAGE_READY -> RECOVERING -> VALIDATED/UNVERIFIED/PARTIAL/FAILED`).
