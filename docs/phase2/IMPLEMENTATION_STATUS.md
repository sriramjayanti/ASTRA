# ASTRA Phase 2 — Implementation Status Report

| Requirement / Component | Status | Verified Evidence |
|---|---|---|
| **R1 — Live/OTA Streaming, Burst Queue, `<=10s` Triage** | **COMPLETE** | `phase2/sources/`, `phase2/streaming/`, `phase2/triage/`, `scripts/run_r1_triage_demo.py`, GUI `LIVE CAPTURE` button; **`0.70s–1.02s`** CPU latency |
| **R2 — Independent Blind Benchmark (336+ captures, 8 mods, 0–20 dB)** | **BENCHMARKED** *(partial accuracy gap on un-tuned mods)* | `scripts/run_r2_full_recovery_benchmark.py` (336 framed CRC-16 + 24 noise); `2-FSK/4-FSK/MSK/BPSK = 100%` Top-1, `QPSK = 80.95%`, `Noise FPR = 0.0%`; real blind CRC-16 = `9.52%` on BPSK (0 false positives) |
| **NFR — `1s @ 1 MS/s < 30s` on Laptop CPU** | **PASS** | `scripts/benchmark_cpu_1msps.py`: **`0.898 s`** total (`triage: 776.78 ms`), detected late burst at `419,780..436,518` (true `420,000`) |
| **Bitstream Transformer (`best_model.pt`)** | **WIRED** | `load_checkpoint()` updated to support `state_dict` + DataParallel prefix; `best_model.pt` loads cleanly |
| **Investigation / Experiments / Evidence Graph** | **COMPLETE** | `phase2/investigation/`, `phase2/experiments/`, `phase2/evidence/`, `phase2/orchestration/` |
| **Modulation Capability Registry (L1–L7)** | **COMPLETE** | `phase2/modulation_registry/registry.py` (15 active classes + `UNKNOWN`, dynamic eligibility) |
| **GUI Hang & Hardcode Fixes** | **COMPLETE** | Moved `run_full_pipeline()` off Qt UI thread; added `closeEvent()`; removed fabricated CRC/frame/baud fallbacks |
| **Remaining Priorities (MC-3 / MC-4)** | **NEXT** | R3 (HTML/PDF/SigMF + 50-capture batch), R4 (FastAPI RBAC/429/audit log), R5 (`en`/`te`/`hi` + TTS + 360px web companion), higher blind CRC pass rate via symbol-rate/FSK/QAM fine-tuning |
