# ASTRA — Dependency-Aware Technical Implementation Roadmap

*(Strictly ordered by engineering dependencies and official marks; no team member names or ownership assignments.)*

| Milestone | Priority | Objective | Prerequisites | Key Deliverables | Acceptance Criteria | Official Req |
|---|---|---|---|---|---|---|
| **M1: Env & Perf Stabilization** | **P0** | Install Phase-2 libs; verify CPU `<30s` path | `phase-2` baseline | `requirements_phase2.txt`; RF `n_jobs=1`; burst-windowed full-file scan; decimated IF baud search | `1M` samples (`1s @ 1 MS/s`) `<30s` on CPU; existing `25+196` tests pass | **NFR** |
| **M2: Registry, Contracts & SQLite** | **P0** | Decouple 16-class taxonomy from L1–L7 capabilities; add shared DB | M1 | `phase2/modulation_registry/`, `phase2/contracts/`, `phase2/storage/sqlite_db.py`, `models/model_manifest.json` SHA-256 update | Dynamic `list_eligible(min_level=6)` returns `>=8` mods; DB WAL CRUD tests pass | **R2, R3, R4** |
| **M3: Acquisition & Burst Stream** | **P1** | Live RTL-SDR + OTA replay + auto burst detector | M2 | `phase2/sources/`, `phase2/streaming/ring_buffer.py`, `phase2/bursts/detector.py` | Auto-crops & queues bursts; `>=3` real/OTA captures processed | **R1** (10 pts) |
| **M4: Path A Rapid Triage** | **P1** | Emit mod, baud, CFO, SNR, quality `<=10s` per burst | M2, M3 | `phase2/triage/rapid_triage.py` + multi-window burst inference + OOD noise gate | Triage ready in `<=10s`; noise FPR reduced from `74%` to `<5%` | **R1** (10 pts) |
| **M5: Demod & Recovery Fixes** | **P0** | Fix `OQPSK`/ASK sync & close baud/mod accuracy gap for R2 | M2, M4 | Fix `OQPSK` linear PSK routing, ASK envelope AGC, calibrate/retrain 16-class + baud models on clean `source_id` split | Blind `Mod Acc >=90%` (@ `>=10 dB`) and `CRC Pass >=80%` (@ `>=12 dB`) | **R2** (9 pts) |
| **M6: Blind Benchmark Suite** | **P1** | Independent 300+ capture 0–20 dB benchmark & curves | M2, M5 | `phase2/benchmark/{generator,runner,evaluator}.py`, SNR & Top-1 vs Top-K plots | `>=300` captures, fixed seed, zero oracle leakage, plots exported | **R2** (9 pts) |
| **M7: FastAPI & Security (RBAC)** | **P1** | Shared REST/SSE API, Argon2id, JWT, `403`/`429`, audit log | M2, M4 | `phase2/api/`, `phase2/auth/`, `phase2/security/` | `401`, `403`, `422`, `429` & audit log tests pass | **R4** (7 pts) |
| **M8: Reporting & SigMF Export** | **P1** | HTML/PDF analyst report, 50-capture batch, SigMF | M5, M7 | `phase2/reporting/{html_pdf,batch,sigmf_io}.py` | Report has all plots & rejection reasons; 50-file batch & SigMF round-trip pass | **R3** (7 pts) |
| **M9: Multilingual UI & A11y** | **P1** | `en`/`te`/`hi`, TTS/buzzer alerts, 360px web UI, 5-step onboarding | M7, M8 | `phase2/locales/{en,te,hi}.json`, `phase2/web/`, `astra_gui/` i18n + `closeEvent` fix | Zero hardcoded English; `te-IN` speech; 360px no horiz scroll; Lighthouse `>=90` | **R5** (5 pts) |
| **M10: Coverage & Demo Packaging** | **P1** | `>=60%` coverage, E2E test, 1-command startup, README, video | M1–M9 | `phase2/tests/e2e/`, `start_astra.ps1`, `README.md`, `phase2-final` tag | `pytest --cov=phase2 >=60%`; 1-command clean launch verified | **NFR** (4 pts) |
