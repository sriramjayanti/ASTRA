# ASTRA Phase 2 — CPU Performance Measurements (NFR)

## Measured `1s @ 1 MS/s` (`1,000,000` Samples) on Laptop CPU
Source: `scripts/benchmark_cpu_1msps.py` → `outputs/cpu_1msps_perf.json`

| Metric | Measured Value | Target | Status |
|---|---:|---:|:---:|
| **Sample Count** | `1,000,000` (`1.0 s @ 1 MS/s`) | `1,000,000` | PASS |
| **True Burst Offset** | `420,000` | Full-capture scan | PASS |
| **Detected Burst Span** | `419,780 .. 436,518` | Zero prefix truncation | PASS |
| **Path A Rapid Triage Latency** | **`776.78 ms`** | `<= 10,000 ms` | **PASS (12.9× faster)** |
| **Total End-to-End CPU Time** | **`0.898 s`** | `< 30.0 s` | **PASS (33.4× faster)** |

## Key Optimizations Applied
1. Vectorized $\mathcal{O}(N)$ energy burst detection across all `1,000,000` samples (`phase2/investigation/engine.py`).
2. Active-burst slicing in `RapidTriageEngine.triage_burst()` (fixed prefix-noise bug).
3. `RandomForestSupportEngine` single-thread `n_jobs=1` override to eliminate `joblib` spawn overhead.
4. `weighted_probability` fusion (`0.65 / 0.35`, `T=1.5`) eliminating `LearnedFusionMLP` pass.
5. Cached 256-entry CRC tables (`_CRC_TABLE_CACHE`) and vectorized Viterbi branch metrics (`astra_fec/src/viterbi.py`).
