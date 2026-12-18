# ASTRA — Two-Path Recovery & Job Lifecycle Architecture

**Design Goal:** Deliver preliminary intelligence in `<= 10s` (Path A) while executing full physical/channel recovery asynchronously (Path B) without duplicating inference code.

---

## 1. Asynchronous Job Lifecycle State Machine

```text
QUEUED -> PROCESSING -> TRIAGE_READY -> RECOVERING -> VALIDATED
                                                  \-> PARTIAL
                                                  \-> UNVERIFIED
                                                  \-> FAILED
  (any active state) -> CANCELLED
```

- **`TRIAGE_READY`**: Path A (Stages 0–5) complete; persisted to SQLite and pushed to Desktop/Mobile UI within `<= 10s`.
- **`RECOVERING`**: Path B (Stages 6–14) actively executing candidate beam.
- **Terminal States**:
  - `VALIDATED`: CRC / frame / syndrome validation passed (`crc_passed == True`).
  - `PARTIAL`: Sync locked & bitstream structure detected, but CRC not confirmed.
  - `UNVERIFIED`: Bits extracted (`best_bits` present) with no CRC/frame confirmation (UI must **never** label these as verified payloads).
  - `FAILED` / `CANCELLED`: Runtime error, timeout, or user cancellation.

---

## 2. Path A vs. Path B Division of Work

| Path | Stages | Target Latency | Outputs Persisted to SQLite |
|---|---|---|---|
| **Path A: Rapid Triage** | Stage 0 (Burst) + Stage 1 (Norm) + Stage 2 (PSD/OBW/SNR/CFO) + Stage 3 (Mod AI) + Stage 4 (Baud) + Stage 5 (Candidates) | **`<= 10s` / burst** | `capture_id`, `burst_id`, `analysis_id`, `timestamp`, `duration_ms`, `sample_rate_hz`, `estimated_mod`, `topk_mods`, `estimated_baud`, `topk_bauds`, `cfo_hz`, `snr_db`, `bandwidth_hz`, `confidence`, `quality_flags`, `triage_latency_ms`, `status="TRIAGE_READY"` |
| **Path B: Full Recovery** | Stage 6 (Sync) + Stage 7 (Demod/LLR) + Stage 8 (Deinterleave) + Stage 9 (FEC) + Stage 10 (CRC) + Stage 11 (Rank) + Stage 12–13 (Bitstream/Transformer) + Stage 14 (Payload/Explain) | **`< 30s` total** (1s @ 1 MS/s CPU) | Updates same `analysis_id` row with winning & rejected `candidates`, `sync_metrics`, `fec_code`, `crc_passed`, `bitstream_regions`, `payload_hex/ascii`, `explanation`, and terminal `status` |

---

## 3. Shared Data Integrity Rules

1. Both paths share intermediate normalized burst buffers and Stage 2–5 outputs via an in-memory `AnalysisContext` passed to Path B, avoiding recomputing FFT/PSD/ResNet1D/SymbolRate.
2. When Path B finishes, it updates the SQLite `analyses` table atomically and emits an SSE/WebSocket event (`analysis_updated`) so Desktop and Mobile views refresh seamlessly.
