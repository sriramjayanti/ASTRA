# ASTRA — Compliance Report (`HWA26-WM33`)

Back to [`README.md`](../README.md) · Master map: [`EVIDENCE.md`](../EVIDENCE.md) · Metrics: [`RESULTS.md`](../RESULTS.md)

This report maps actual verified evidence to each of the 24 acceptance criteria without awarding invented marks.

| Check | Target | Measured / Observed | Status |
|---|---|---|---|
| **R1.1** | Live SDR or declared OTA near real time | 3 OTA + 3 live KiwiSDR streams (receive-only) | **STORED EVIDENCE** |
| **R1.2** | Auto burst detect + queue (no crop) | `+8 dB` energy gate, hold 2 chunks, `queue.Queue` | **VERIFIED** |
| **R1.3** | 4 estimates within `<= 10 s` | Max queue-inclusive `2.43 s` (22/22 bursts) | **STORED EVIDENCE** |
| **R1.4** | >= 3 distinct real transmissions | 3 SHA-256-distinct OTA + 3 live KiwiSDR | **STORED EVIDENCE** |
| **R2.1** | >= 300 captures, 8+ mods, 0–20 dB, fixed seed | `324` signal + `18` OOD, `9` mods, seed `20261219` | **STORED EVIDENCE** |
| **R2.2** | Mod acc >= 90% @ SNR >= 10 dB | **`93.06%`** (`201/216`) | **STORED EVIDENCE** |
| **R2.3** | CRC pass >= 80% per mod @ SNR >= 12 dB | **`91.36%`** overall (`148/162`), 9/9 mods >= 80% | **VERIFIED** |
| **R2.4** | Top-K vs Top-1 CRC gain reported | `17.90%` → **`91.36%`** (`+73.46 pp`, `K=48`) | **STORED EVIDENCE** |
| **R3.1** | PDF/HTML report w/ plots & rejections | `cap_0001_report.html/.pdf` + unit test pass | **VERIFIED** |
| **R3.2** | SYNC/HEADER/PAYLOAD/CRC structure | Verified on `cap_0001`; unframed OTA = `Estimated (Unverified)` | **VERIFIED** |
| **R3.3** | Batch-50 folder + summary table | 50/50 real slices, 0 errors, `67.35 s` (`0/50` CRC) | **VERIFIED** |
| **R3.4** | SigMF export & reopen | SigMF v1.2 round-trip verified | **VERIFIED** |
| **R4.1** | `analyst`/`admin` login + 403 | FastAPI + JWT + bcrypt; 403 verified | **VERIFIED** |
| **R4.2** | Validation + 429 + graceful errors | 422 path traversal; 429 w/ `Retry-After` | **VERIFIED** |
| **R4.3** | Hashed passwords, `.env`, redaction | Zero hardcoded secrets; payload gated | **VERIFIED** |
| **R4.4** | Admin-only audit log | JSONL log; admin 200, analyst 403 | **VERIFIED** |
| **R5.1** | EN / TE / HI switcher | `201`/`201`/`199` phrases + `51` keys | **VERIFIED** |
| **R5.2** | Icons, colors & voice/chime alerts | Banner + chime + TTS (OS voice caveat) | **VERIFIED** |
| **R5.3** | 360 px no horiz scroll, audit >= 90 | **`100.0/100`** (`18/18` checks, 0 critical) | **VERIFIED** |
| **R5.4** | Replayable onboarding <= 5 steps | Exactly 5 steps via `? Tour` | **VERIFIED** |
| **NFR.1** | 1 s @ 1 MS/s CPU `< 30 s` | `0.898 s` triage / `19.69 s` full | **STORED EVIDENCE** |
| **NFR.2** | Automated tests >= 60% coverage | **`79%`** (`35/35` `phase2/tests` passed) | **VERIFIED** |
| **NFR.3** | E2E / integration test | `tests/test_smoke.py` (`18/18`) + UI (`13/13`) | **VERIFIED** |
| **NFR.4** | One-command setup + README | `start_astra_r5.cmd` + `README.md` | **VERIFIED** |
