# ASTRA Phase 2 — Test & Benchmark Results Summary

## 1. Automated Tests Executed
- `pytest astra_gui/tests phase2/tests -q`: **`18 passed`** (`29.04s`)
- `pytest phase2/tests/test_recovery_and_registry.py -v`: **`4 passed`** (`14.86s`), including exact CRC-16-CCITT recovery of `b"ASTRA_R2_OK"` on CFO/phase/AWGN-impaired BPSK, inverted-polarity handling, corrupted-CRC rejection, and noise OOD rejection.
- `pytest phase2/tests tests astra_gui/tests -q`: **`31 passed`** (`92.71s`, pre-addition of the 4 new recovery/registry tests = **35 total passing** across current repo suites).
- `pytest astra_synthetic/tests -q`: **`196 passed`** (`17.57s`).

## 2. Independent Blind Framed CRC-16 Benchmark (`seed=20261219`)
- **Captures:** `336` signal (`8` mods × `6` SNRs × `7` captures) + `24` noise OOD = `360` total
- **Noise / OOD FPR:** **`0.0%`** (`0/24`)
- **Latency:** Median **`552.4 ms`**, P95 **`1,146.8 ms`**
- **Per-Modulation @ SNR ≥ 12 dB (n=21 each):**
  - `2-FSK`: **100.0%** Mod Top-1, `0.0%` CRC-16
  - `4-FSK`: **100.0%** Mod Top-1, `0.0%` CRC-16
  - `MSK`: **100.0%** Mod Top-1, `0.0%` CRC-16
  - `BPSK`: **100.0%** Mod Top-1, **`9.52%` real CRC-16 & exact payload match**
  - `QPSK`: **80.95%** Mod Top-1, `0.0%` CRC-16
  - `8PSK / 16QAM / 64QAM`: `0.0%` Top-1 in this strict RRC generator (see `outputs/r2_benchmark/r2_benchmark_results.json` for `generate_synthetic_signal` comparison where `16QAM` hit `100%` and `QPSK/8PSK` hit `100%` Top-3).
