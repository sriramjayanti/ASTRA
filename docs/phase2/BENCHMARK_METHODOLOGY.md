# ASTRA Phase 2 — Independent Blind Benchmark Methodology

- **Three-Component Isolation:**
  1. **Generator:** `scripts/run_r2_full_recovery_benchmark.py` encodes real `[SYNC(32b)][LEN(8b)][PAYLOAD(10B)][CRC-16-CCITT(16b)]` frames across 8 eligible modulations (`BPSK, QPSK, 8PSK, 16QAM, 64QAM, 2-FSK, 4-FSK, MSK`) × 6 SNRs (`0, 5, 10, 12, 15, 20 dB`) × 7 captures/cell = **336 signal captures + 24 noise OOD captures (360 total)** with fixed seed `20261219`.
  2. **Blind Inference:** `UnifiedRecoveryPipeline.analyze(iq, fs, top_k=1/3)` receives only `(iq, sample_rate_hz)` with anonymous IDs. Zero ground-truth labels, baud rates, payloads, or frame boundaries enter inference.
  3. **Independent Evaluator:** Compares predictions and CRC-verified payloads strictly post-inference.
- **Artifacts:**
  - `outputs/r2_full_recovery/r2_full_recovery_summary.json`
  - `outputs/r2_full_recovery/r2_full_recovery_rows.csv`
  - `outputs/r2_full_recovery/r2_full_crc16_vs_snr.png`
  - `outputs/r2_benchmark/r2_accuracy_vs_snr.png`
  - `outputs/r2_benchmark/r2_topk_vs_top1_crc.png`
