# ASTRA — Benchmark Integrity, Leakage & Reproducibility Report
**Audit Date:** 2026-12-17

---

## 1. Critical Finding: Blind vs. Oracle-Assisted Contamination in `benchmark_end_to_end_astra.py`

Inspection of `scripts/benchmark_end_to_end_astra.py` (the source of the metrics in `RESULTS.md` for `ASTRA_FINAL_TEST_SET`, 1,050 captures) reveals **direct ground-truth injection** in Stages 6–9:

| Line(s) | Exact Code Observed | Impact on Reported Metrics |
| :--- | :--- | :--- |
| **L160** | `fs = float(record["sample_rate_hz"])` | Sample rate is provided from `ground_truth.json` (realistic for `.wav`/SigMF, not raw `.iq`). |
| **L290** | `sync_target = {"modulation": gt_mod, "symbol_rate_hz": gt_baud, "sample_rate_hz": fs, "candidate_id": f"gt_{sig_id}"}` | **Oracle-assisted!** Stage 6 Synchronization (`99.90%` lock rate) and Stage 7 Demodulation were run on **ground-truth `gt_mod` and `gt_baud`**, NOT on the blind Stage 5 candidate beam. |
| **L327** | `input_bits = (demod_bits if demod_bits is not None else gt_mod_bits)[:2048]` | **Oracle fallback!** When demodulation failed (`demod_bits is None`), Stages 8 & 9 received ground-truth `gt_mod_bits` directly. |
| **L330, L338** | `is_int_in_topk = (gt_int.lower() in surviving_ints or gt_int.lower() == "none")` | Uncoded/uninterleaved captures (`"none"`) automatically count as passing (`100.00%` interleaver, `74.10%` FEC). |

---

## 2. Classification of Existing Benchmarks

### Category 1: Genuinely Blind Evaluation Metrics
- **Noise False-Positive Rate (`RESULTS.md`):** **0.00%** (50/50 pure noise captures rejected, `benchmark_end_to_end_astra.py:175`).
- **Modulation Top-1 / Top-3 / Top-5 (`RESULTS.md`, 1,000 signals, 10 classes):** **32.70% / 70.20% / 87.40%** (`v2`/`v1` pre-16-class checkpoint).
- **Symbol Rate Top-1 / Top-3 / Top-5 (`RESULTS.md`):** **29.20% / 54.40% / 65.10%**.
- **V3 Blind Modulation Benchmark (`checkpoints/v3_evaluation_report.json`, 1,100 captures, 11 classes):** **41.00% Top-1**, **79.18% Top-3**, **40.10% Macro-F1**, **41.31% Macro Precision**, **94.10% Macro Specificity**.
- **End-to-End Pipeline Top-1 (`RESULTS.md`, `L346`):** **8.90%** (89/1,000 — reflects true blind Top-1 modulation $\times$ Top-1 baud match).
- **70-Capture 14-Waveform Suite (`docs/FULL_VERIFICATION_RESULTS.json`):** **2/70 (2.9%)** exact match (recorded *before* fixing `Spectrogram2DAdapter` weight loading and `statistical_gating.py` wiring).

### Category 2: Oracle-Assisted Diagnostic Evaluation
- **Stage 6 Sync Lock Rate (`RESULTS.md`):** **99.90%** (uses `gt_mod`, `gt_baud` at `L290`).
- **Stage 8 Interleaver in Top-K (`RESULTS.md`):** **100.00%** (uses `gt_mod_bits` fallback at `L327` + `"none"` pass at `L330`).
- **Stage 9 FEC in Top-K (`RESULTS.md`):** **74.10%** (uses `gt_mod_bits` fallback + `"none"` pass at `L338`).
- **Oracle Ladder (`scripts/run_oracle_ladder.py`, `checkpoints/oracle_ladder_results.json`, 100 captures):** Explicitly labeled diagnostic ladder: Rung A (100.0%), Rung B (100.0%), Rung C Top-1/3 (78.0% / 80.0%), Rung D Top-1/3 (74.0% / 77.0%).

### Category 3: Isolated Component Evaluation
- **Bitstream Structure Transformer (`checkpoints/bitstream_transformer/training_metrics.json`):** **0.7965** validation Macro-F1 on 118 held-out synthetic framed windows.
- **Learned Fusion MLP (`checkpoints/astra_learned_fusion.pt`):** **43.33%** OOF validation accuracy on 360 held-out V3 windows (`1,440` train / `360` val OOF windows split by capture).
- **Pytest Unit & Integration Suite (`pytest -q`):** **25 passed in 26.71s**.

---

## 3. Data Leakage & Reproducibility Audit

| Check | Result | Evidence |
| :--- | :--- | :--- |
| **Window/Capture Leakage in `ASTRA_MODULATION_DATASET_V2`** | **CLEAN (0 overlaps)** | `train.csv` (4,900), `validation.csv` (1,050), `test.csv` (1,050) have **0 overlapping `source_id`s** (`train&val=0`, `train&test=0`, `val&test=0`). |
| **Window/Capture Leakage in `ASTRA_MODULATION_V3_AUGMENTED`** | **CLEAN (0 overlaps, 0 duplicates)** | `train` (1,920) and `val` (480) have **0 overlapping `source_id`s** and **0 duplicate IQ file MD5 hashes** across all 2,400 captures. |
| **Duplicate Dataset Folders** | **1 duplicate pair found** | `datasets/astra_synthetic_v1` and `datasets/test_100_signals` both contain 524 files (6.46 MB) with identical extension counts. |
| **Stale Benchmark Artifacts** | **PRESENT** | `RESULTS.md` and `docs/FULL_VERIFICATION_RESULTS.json` predate the `Spectrogram2DAdapter`, `statistical_gating`, `PipelineScoringEngine`, and `LearnedFusionMLP` fixes; `models/model_manifest.json` does not yet list `astra_learned_fusion.pt` or `bitstream_transformer/best_model.pth`. |
| **Reproducibility Gaps** | **PARTIAL** | `astra_cli/analyze.py` caps input to `iq_norm[:32768]`, whereas `benchmark_end_to_end_astra.py` evaluates `raw_iq[:8192]` for symbol rate and uses oracle `gt_mod`/`gt_baud` downstream. |
