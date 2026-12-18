# ASTRA — Next Implementation Plan (Prioritized)
**Audit Date:** 2026-12-17

> **Rule:** Preserve all existing working functionality; every phase below has explicit dependencies and acceptance criteria.

---

## Phase 1 (P0): Build a True Blind End-to-End Benchmark & Reconcile `RESULTS.md`
- **Why First:** Current `RESULTS.md` mixes blind Stage 3–4 metrics with oracle-assisted Stage 6–9 metrics (`benchmark_end_to_end_astra.py:290, 327`). Without a pure blind benchmark, improvements cannot be measured honestly.
- **Files to Create / Modify:**
  - Create `scripts/run_true_blind_benchmark.py` (using `astra_cli.analyze.run_full_pipeline()` with **zero** `ground_truth` passed into any stage; only compare outputs against `ground_truth.json` *after* inference).
  - Separately log: Signal Detection FPR, Mod Top-1/Top-K, Baud Top-1/Top-K, Blind Sync Lock, Demod BER, Interleaver Top-K, FEC Top-K, Frame Recovery, Exact Payload Recovery, and Latency.
- **Acceptance Criteria:** 100% blind execution on `ASTRA_FINAL_TEST_SET` (1,050 captures) + `full_verification_suite` (70 captures), with zero oracle fallbacks.

## Phase 2 (P0): Generate Controlled 16-Class Full-Lineage Dataset (`astra_synthetic`)
- **Why:** `ASTRA_MODULATION_V3_AUGMENTED` only has 150 captures/class (2,400 total) and lacks FEC/interleaver/payload ground truth, while `ASTRA_FINAL_TEST_SET` only covers 10 modulations.
- **Dependencies:** `astra_synthetic` 8 engines (already implemented).
- **Files to Create / Modify:**
  - Create `scripts/generate_16class_full_chain_dataset.py` using `astra_synthetic.orchestration` to generate **1,500–2,000 captures/class** (24,000–32,000 total) across all 16 classes (`SNR: -4 to +22 dB`, `CFO`, `timing offset`, `multipath`, `Block/Conv/Diag/PRBS` interleavers, `Viterbi/RS/LDPC` FEC, plus deliberately unrecoverable negative samples), split strictly by `source_id` before windowing.
- **Acceptance Criteria:** Zero `source_id` overlap across train/val/test, complete `.truth.json` lineage, and balanced 16-class counts.

## Phase 3 (P1): Retrain 16-Class `ResNet1DV2`, `SpectrogramCNN2DV2`, `LearnedFusionMLP` & `PipelineScorer`
- **Dependencies:** Phase 2 dataset.
- **Files to Modify / Run:**
  - `scripts/train_modulation_models_v3.py` $\rightarrow$ retrain `astra_resnet1d_v2.pt` and `astra_spectrogram_cnn_v2.pt` on CUDA.
  - `scripts/train_learned_fusion.py` $\rightarrow$ retrain `checkpoints/astra_learned_fusion.pt` on held-out OOF captures.
  - Retrain `checkpoints/pipeline_scorer_xgb/` on 16-class blind candidate trajectories.
  - Update `models/model_manifest.json` with new SHA-256 hashes and register `astra_learned_fusion.pt` + `bitstream_transformer/best_model.pth`.
- **Acceptance Criteria:** Measurable Top-1 improvement over V3 baseline (`41.00%`) on held-out blind test set, with 0.00%–2.00% noise FPR.

## Phase 4 (P1): Fix `OQPSK` / `GMSK` Routing & ASK AGC in Stages 6–7
- **Dependencies:** Phase 1 blind baseline.
- **Files to Modify:**
  - `astra_config/classes.py` & `astra_modulation_v2/class_schema.py`: stop aliasing `OQPSK` to `MSK` (route `OQPSK` to linear PSK with half-symbol Q-offset).
  - `astra_synchronization/src/carrier.py`: add dedicated AGC/amplitude-level tracking for `4-ASK`, `8-ASK`, and `OOK`.
  - `astra_modulation_v2/class_schema.py`: clean up stale `11-class` docstrings.
- **Acceptance Criteria:** `full_verification_suite` `OQPSK`, `4ASK`, `8ASK`, and `OOK` achieve clean sync lock and $<10^{-2}$ BER at high SNR.

## Phase 5 (P2): Real-World Satellite / OTA Readiness & Packaging
- **Dependencies:** Phases 1–4.
- **Scope:**
  - Add CCSDS pseudo-randomizer ($x^8+x^7+x^5+x^3+1$) and dynamic FLL+PLL Doppler-rate tracking in `astra_synchronization` / `astra_fec`.
  - Add `astra_synthetic/tests` to `pyproject.toml` `testpaths` and add `closeEvent` worker cancellation in `astra_gui/src/app/main_window.py`.
  - Validate on licensed external OTA slices (e.g., `Panoradio HF` / `RadioPile` CC-BY slices).
