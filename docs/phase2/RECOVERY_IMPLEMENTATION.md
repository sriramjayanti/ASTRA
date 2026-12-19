# ASTRA Phase 2 — Signal Recovery Implementation Report

## 1. Key Components Wired & Verified
- **Bitstream Transformer Checkpoint Compatibility (`astra_bitstream_transformer/src/utils.py`):** Updated `load_checkpoint()` to accept both `model_state_dict` and `state_dict` (stripping `module.` DataParallel prefix when present), enabling Purnendra's `best_model.pt` (30.1 MB) to load cleanly.
- **Preferred Checkpoint Selection (`astra_cli/analyze.py`):** Prefers `checkpoints/bitstream_transformer/best_model.pt`, falling back to `best_model.pth`.
- **Unified Blind Recovery Pipeline (`phase2/receiver/recovery_pipeline.py`):**
  - Connects `SignalInvestigationEngine` (full-capture burst detection) → `RapidTriageEngine` (Path A `<= 10s`) → `ModulationCapabilityRegistry` (dynamic L1–L7 routing) → `AdaptiveExperimentManager` (Top-1 / Top-K / adaptive beam) → `SynchronizationEngine` → `DemodulationEngine` → `scan_crc16_frames()` (real CRC-16-CCITT validation under direct & inverted polarity) → `EvidenceGraphEngine` DAG provenance.
- **Critical Bug Fixed (`phase2/triage/rapid_triage.py`):** Normalized `iq[profile.burst_start : profile.burst_end]` (active burst) instead of `iq[:2048]` (prefix noise), verified on a `1,000,000`-sample capture with burst at offset `420,000`.
- **GUI Hang & Hardcode Fixes (`astra_gui/src/app/pipeline_controller.py`, `main_window.py`):** Moved `run_full_pipeline()` off the main Qt UI thread, added `closeEvent()` worker cancellation, removed fake `b"\x00"*8` / `crc_valid: True` / `[9600.0]` / `0.96` fallbacks.
