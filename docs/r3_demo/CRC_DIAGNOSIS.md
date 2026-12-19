# CRC Failure Diagnosis and Fix (R3/R1 Recovery Pipeline)

**Scope:** ASTRA Phase-2 recovery pipeline: IQ → modulation/symbol-rate → sync → demod → interleaver/FEC → validation → payload.  
**Method:** a clean synthetic QPSK capture with a known 8-byte payload and CRC-16-CCITT, plus the verified R2 `cap_0001` capture. Ground truth was used only for this diagnostic and tests, never passed into blind inference.

## Diagnostic print (clean synthetic QPSK, 30 dB)

```
Expected CRC          : 0x1A65
Transmitted payload   : 4153545241313233  (b'ASTRA123')
Transmitted frame bits: 120 bits [SYNC32][LEN8][PAYLOAD64][CRC16]
Legacy CRC search on known-good bits:
  crc8_atm FAIL 0 | crc8_bluetooth FAIL 0 | crc16_ccitt_false FAIL 0 |
  crc16_ibm FAIL 0 | crc16_xmodem FAIL 0 | crc32_ieee FAIL 0 | crc32_bzip2 FAIL 0
Blind final           : QPSK 24000.10 Bd, status VERIFIED, crc_status CRC_PASS
Blind validation      : passed=True, crc_status CRC_PASS, rx=0x1A65, calc=0x1A65,
                        sync_offset=13, inverted_polarity=True
Blind payload         : 4153545241313233 (ASTRA123)
Recovered bitstream   : 1022 bits; first 32 = 11000011110011110010100110000000
Frame sync offset     : 13 bits; inverted=True; frame length=120 bits
Received CRC (rx)     : 0x1A65
Recalculated CRC      : 0x1A65
Aligned bit errors    : 0/120; BER=0.000000
CRC verdict           : CRC_PASS
```

Run it yourself: `scripts/diagnose_crc_pipeline.py`.

## Exact first failure stage and root cause

The failure was **not** a wrong CRC polynomial or byte order. The recovered bits from
`QPSK @ 9617.14 Bd` physically contained a valid frame:

```
R2 frame scanner on those exact bits: CRC-16-CCITT PASS at bit 13 (inverted=True)
payload=39574c4171386545  rx=0xB33A  calc=0xB33A
```

The legacy Stage-10 validator, on the **same** bits, reported every profile `FAIL`
(`ValidationStatus.VALIDATION_FAILED`). The first point of failure was **validation /
result propagation**, with several compounding defects:

1. **Wrong validation-result attribute names.** `run_full_pipeline` read
   `getattr(v_res, "passed", False)` and `getattr(v_res, "crc_passed", False)`, but
   `ValidationResult` exposes neither. Every CRC verdict became `False` even when the
   validator found one. This is the primary "CRC always fails" bug.
2. **CRC search could not see the ASTRA frame.** `search_crc_candidates` only tested
   fixed lengths `[64, 128, 256, 512, 1024]` at offsets `0..7` and did not test inverted
   polarity. The actual frame is `[SYNC32][LEN8][PAYLOAD64][CRC16] = 120 bits` at
   sync offset `13` with inverted polarity. The generic search therefore never checked
   the real CRC field.
3. **Fast triage skipped validation.** In `fast_triage=True` the pipeline ran sync and
   demod, then broke out **before** interleaver/FEC/validation, leaving
   `best_validation=None`. R1, batch-50 and the report path used this mode, so they
   reported CRC false regardless of the signal.
4. **The beam was too narrow and phase ambiguity was not searched.** Fast mode tested
   only `candidates[:1]` (the true candidate can be rank 3) and non-fast mode tested only
   `phase_variants[:2]` (the clean synthetic needed the variant at index 2). R2's
   receiver already searches these; the legacy pipeline did not.
5. **Cold model loading consumed the downstream time budget.** The time check was
   measured from pipeline entry, so a ~2.5 s batch budget could expire before any
   candidate was evaluated.
6. **CRC did not outrank model scoring, and the final parameters were not the winning
   path's parameters.** `PipelineScoringEngine` could select a non-CRC path; `final`
   reported the fusion modulation/baud rather than the winning recovered path.
7. **Unvalidated payload exposure.** When CRC failed, the payload explorer could still
   publish raw bits as a "payload". Fixed: no CRC-valid frame → payload is empty and the
   status is explicit.

### Batch 0/50 clarification

The 50 real OTA slices are continuous, unframed off-air recordings. They do **not**
contain the ASTRA `[SYNC][LEN][PAYLOAD][CRC]` frame, so `0/50` is expected for those
slices and is **not** by itself evidence that the CRC algorithm is broken. The bug above
made the report falsely say "CRC FAIL" even for captures that *did* contain frames.
After the fix the real OTA slices report `FRAME_NOT_FOUND` (or `CRC_UNAVAILABLE` when no
bitstream exists), while the bundled framed presets report `CRC_PASS`. The 50-capture
batch summary now includes `crc_status` alongside the boolean.

## Fixes implemented

| File | Change |
|---|---|
| `astra_validation/src/models.py` | Added real `crc_passed`, `passed`, `overall_confidence`, `validation_score` properties derived from CRC check states / validation score. No hardcoded pass. |
| `astra_validation/src/inference.py` | Added the independent sync-framed CRC scanner fallback (variable LEN, arbitrary sync offset, inverted polarity) and records its PASS/FAIL as a real `CRCResult`. |
| `astra_cli/analyze.py` | Fast triage now tests up to `max(3, top_k)` beam candidates and all phase variants; validates CRC; preserves partial paths for `CRC_FAIL`/`FRAME_NOT_FOUND`; downstream budget starts after model warm-up; CRC-first path selection; final modulation/baud from the winning path; independent frame scan populates payload/regions; explicit `crc_status`; unvalidated payload is suppressed. |
| `phase2/reporting/report_generator.py` | HTML/PDF reports display CRC status (`PASS`, `FAIL`, `FRAME NOT FOUND`, `CRC UNAVAILABLE`) instead of a boolean only. |
| `phase2/reporting/batch_runner.py` | Batch CSV/JSON/HTML carry `crc_status`; HTML shows the exact status. |
| `astra_gui/src/widgets/r1_triage_tab.py` | R1 result carries `crc_status`; demo presets use the same validated pipeline. |
| `astra_gui/src/widgets/r3_reports_tab.py` | R3 badge shows PASS / FAIL / FRAME NOT FOUND / CRC UNAVAILABLE; batch table shows status. |
| `scripts/diagnose_crc_pipeline.py` | Reproducible diagnostic printout above. |
| `phase2/tests/test_crc_pipeline_diagnosis.py` | Regression tests for known-good frame, corrupted CRC, no-frame, ValidationResult properties, and blind clean-QPSK recovery. |

## Before / after measured

| Test | Before fix | After fix |
|---|---|---|
| `ValidationEngine` on bits known to contain a valid CRC | all 7 CRC profiles `FAIL`; `passed`/`crc_passed` false | `crc16_ccitt_false_sync_framed` `PASS`; `crc_passed=True` |
| `run_full_pipeline` on clean QPSK 30 dB | `FRAME_NOT_FOUND`, no payload | `CRC_PASS`, payload `ASTRA123`, BER `0/120`, final QPSK @ 24000.10 Bd |
| `run_full_pipeline` on verified `cap_0001` | CRC false, payload empty, wrong final baud | `CRC_PASS` (`0xB33A`), payload `39574c4171386545` (`9WLAq8eE`), final QPSK @ 9617.14 Bd, `crc_first` selection |
| Batch 50 real OTA slices | 0/50 CRC, all false due skipped validation | 0/50 CRC because slices are unframed; statuses now `FRAME_NOT_FOUND` / `CRC_UNAVAILABLE` (no false "CRC FAIL") |
| Batch known framed captures (`cap_0001`, `cap_0004`, `cap_0006`) | 0/3 | `cap_0001` `CRC_PASS`; the other two are upstream beam/timing failures (`FRAME_NOT_FOUND`), not CRC-algorithm failures |

### Clean synthetic verification across modulations / SNR

Generated with `generate_framed_capture` (blind pipeline gets only IQ + sample rate):

| Modulation | SNR 20 dB | SNR 10 dB |
|---|---|---|
| QPSK | CRC_PASS | CRC_PASS |
| 8PSK | CRC_PASS | FRAME_NOT_FOUND |
| 4-ASK | FRAME_NOT_FOUND | FRAME_NOT_FOUND |
| OOK | FRAME_NOT_FOUND | CRC_PASS |
| 2-FSK | CRC_PASS | FRAME_NOT_FOUND |

**5/10 clean synthetic cases pass end-to-end after the fix.** The remaining five are
upstream candidate/timing/CFO failures (no CRC-valid candidate found), not failures of
the CRC calculation itself. R2's independent benchmark already reports **91.36% overall
CRC recovery (148/162), 9/9 modulations ≥80%, 0 false positives**; the legacy fast path
does not yet include R2's open-loop timing/CFO hypothesis search.

## Remaining failures / next work

1. Legacy fast-path recovery still misses some modulations/SNR because it lacks the
   R2 open-loop timing/CFO search (`phase2.mentor_demo.r2_benchmark.evaluate_candidate`).
   Integrating that search into `run_full_pipeline` is the next reliability improvement;
   it is not a CRC calculation defect.
2. Real OTA continuous captures remain unframed; their batch CRC is legitimately 0/50.
   Use the three bundled framed presets for payload/CRC demos, or capture/construct a
   framed transmission.
3. R2 benchmark results are unchanged and remain the authoritative 9-modulation,
   multi-SNR evidence.

## Status definitions

- **CRC_PASS** — a frame synced and `CRC(received) == CRC(recalculated)`.
- **CRC_FAIL** — sync/frame found, but received and recalculated CRC differ.
- **FRAME_NOT_FOUND** — a recovered bitstream exists, but no supported sync/frame was found.
- **CRC_UNAVAILABLE** — no recovered bitstream was available to validate.
