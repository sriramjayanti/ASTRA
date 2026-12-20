# R3 Batch — R2 Top-K fallback (before/after)

The legacy fast path (`run_full_pipeline`) is fast but uses a narrow blind
candidate search. R3 Batch-50 and R1 uploaded-burst triage now retry only a
failed capture with the R2 Top-K evidence beam:

`fusion top-K modulations` × `SymbolRateEstimator + transition-rate + harmonic bauds`
→ `SynchronizationEngine` → `DemodulationEngine` → CRC-16 scan → early stop.

Fallback is evidence-only: payloads come from CRC-verified demodulated bits, no
ground truth is passed to inference, and a fallback result is accepted only when
its own CRC passes.

## Measured on the same 50 blind signals

| Metric | Legacy fast path | + R2 Top-K fallback |
|---|---:|---:|
| CRC_PASS | 16 / 50 (32%) | **42 / 50 (84%)** |
| CRC pass + payload exact | 16 / 16 | **42 / 42** |
| False positives | 0 | **0** |
| Modulation accuracy | 46 / 50 (92%) | **49 / 50 (98%)** |
| Baud within 1% | 17 / 50 (34%) | **43 / 50 (86%)** |
| FRAME_NOT_FOUND | 32 | **8** |
| CRC_FAIL | 1 | 0 |
| CRC_UNAVAILABLE | 1 | 0 |
| Elapsed (50 files) | 59.9 s | 284.7 s |

`r2_topk_fallback` passed 26 captures that the legacy path missed; the other
16 passes came from the legacy path. All 42 CRC passes matched ground-truth
payloads exactly; there were zero false positives.

Remaining 8 failures: `sig_011` (QPSK 20 dB), `sig_013` (2-FSK 15 dB),
`sig_015` (MSK 12 dB), `sig_023` (4-FSK 12 dB), `sig_031` (2-FSK 12 dB),
`sig_042` (MSK 12 dB), `sig_044` (OOK 20 dB), `sig_050` (4-FSK 12 dB).

R1 burst triage uses the same fallback. Smoke test on `sig_001.wav` (BPSK,
20 dB, legacy `FRAME_NOT_FOUND`): fallback returned `CRC_PASS` and the exact
payload; latency was 50.8 s for this deep-retry path (the R1 preset fast path is
unchanged).

Fresh batch output: `docs/exports/batch_50_r2fallback_20261220/`
Fresh comparison: `outputs/gui_test_50/comparison_r2fallback/`
