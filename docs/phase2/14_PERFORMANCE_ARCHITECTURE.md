# ASTRA — Performance & Latency Budget Architecture (NFR)

**Hardware Baseline:** Windows 10/11 laptop, 12-thread CPU, `Python 3.10.11`. CPU inference is the **mandatory** NFR baseline (`1s @ 1 MS/s < 30s` on CPU); CUDA (`RTX 3050 A`) is optional acceleration.

---

## 1. Latency Measurements vs. Proposed Phase-2 Budget

- **Observed Baseline (before Phase-2 optimization, 20k samples on CUDA+CPU):** `5.62s` (`top_k=2`, `full_verification_suite`), `1.28s–3.59s` (`top_k=1`, warm single capture on `ASTRA_FINAL_TEST_SET`).
- **Identified CPU Bottlenecks (from `cProfile`):**
  1. `astra_symbol_rate/src/instantaneous_frequency.py`: `586 ms` (1.25M Python `max()` calls).
  2. `astra_random_forest`: `190 ms` (`joblib.parallel` thread-pool spawn on `n_jobs=-1` for 1-sample `predict_proba`).
  3. `astra_cli/analyze.py`: Truncates at `[:32768]`, which fails full-file accounting on `1,000,000` samples.

### Proposed Latency Budget for `1,000,000` Samples (`1s @ 1 MS/s`) on Laptop CPU

| Processing Stage | Proposed CPU Optimization | Target Budget (ms) | Path |
|---|---|---:|---|
| Ingestion & Full-File Scan | Streaming float32 read + vectorized DC/RMS | `150 ms` | Path A |
| Burst Detection & Segmentation | Vectorized EMA power + noise-floor trigger across all `1M` samples | `100 ms` | Path A |
| Spectral DSP (PSD, OBW, SNR, CFO) | `scipy.signal.welch` (`nperseg=1024`) on burst(s) | `120 ms` | Path A |
| AI Modulation Fusion (3–5 burst windows) | Cached PyTorch CPU models + `RF(n_jobs=1)` | `450 ms` | Path A |
| Symbol Rate Estimation | Decimated IF + vectorized parabolic peak refinement | `250 ms` | Path A |
| **Path A Total (Rapid Triage)** | **Target `<= 10,000 ms`** | **`~1,070 ms` (~1.1s)** | **Path A** |
| Sync & Demod (Adaptive Beam `<= 3`) | Vectorized RRC + Gardner + Costas + max-log LLR | `2,500 ms` | Path B |
| Deinterleaving & FEC | Vectorized Viterbi (already optimized) + bounded profile beam | `3,500 ms` | Path B |
| Validation, Scorer, Transformer, Payload | `_CRC_TABLE_CACHE` (done) + cached XGBoost/Transformer | `1,200 ms` | Path B |
| DB Persistence & Visual Downsampling | SQLite WAL transaction + 2048-pt plot arrays | `150 ms` | Path B |
| **End-to-End Total (1M Samples on CPU)** | **Target `< 30,000 ms`** | **`~8,420 ms` (~8.4s)** | **A + B** |

*(Note: All Phase-2 numbers above are **PROPOSED** targets; actual CPU timings must be measured via `scripts/benchmark_cpu_1msps.py` after implementation.)*
