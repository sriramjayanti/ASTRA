# Verification Log — Mentor Connect 02

All entries below were executed on the laptop against the committed tree and the actual
artifacts in `outputs/mentor_demo/`. No UI component is claimed to work merely because
its source exists; each was exercised (real window, offscreen real-widget runs, or real
worker runs) as noted.

| # | Check | Command / method | Result |
|---|---|---|---|
| 1 | R1/R2 + GUI automated tests | `.venv\Scripts\python.exe -m pytest astra_gui/tests phase2/tests -q --ignore=phase2/tests/test_r3_reporting.py --ignore=phase2/tests/test_r4_security.py` | **45 passed** (55.8 s), 8 sklearn version warnings |
| 1b | Legacy sync unit suite | `pytest astra_synchronization/tests -q` (current and baseline commit `5c9a8a3` worktree) | **22 passed, 6 pre-existing failures in both** (test bug `estimate_residual_cfo` tuple; QPSK Costas lock threshold; FSK sync lock threshold; zero-CFO QPSK test; two tests calling missing `synchronize_batch`). Not caused by the recovery changes. |
| 2 | R1/R2 independent evidence verification | `python scripts/verify_mentor_r1_evidence.py` · `...verify_mentor_r2_evidence.py` | R1 **28/28** checks pass; R2 **22/22** checks pass (recomputed R2.2/R2.3/Top-K counts, denominators, false positives, demo evidence) |
| 3 | Requirement table rebuild | `python scripts/build_mentor_requirements.py` | 8 VERIFIED · 0 PARTIAL · 0 FAILED · 0 NOT TESTED; `requirements.json` + markdown mirror written |
| 4 | Startup pre-flight | `powershell -File start_mentor_demo.ps1 -ValidateOnly` | dependencies OK; checkpoints 6/6; artifacts OK; 3 OTA recordings; only optional `pyrtlsdr`/`sigmf` warnings |
| 5 | One-command launch (real desktop) | `powershell -File start_mentor_demo.ps1` | ASTRA window opened: title `ASTRA — PHASE 2 — MENTOR DEMONSTRATION — Workspace ready · evidence loaded from outputs/mentor_demo`; evidence screenshot `outputs/mentor_demo/ui/desktop_start_script.png` |
| 6 | Normal workstation launch + top-bar entry | `python -m astra_gui.main` (real desktop); offscreen `ASTRAMainWindow` + `_open_mentor_workspace()` | workstation launched with existing title; **PHASE 2 — MENTOR DEMO** button visible; button opens workspace with 4 tabs |
| 7 | Requirement Overview | real workspace screenshot at 1700×950 + real desktop grab | 8 checks, 8 VERIFIED / 0 FAILED; official requirement, target, actual, timestamp, evidence and working inspect buttons |
| 8 | R1 acquisition + streaming + queue | real `R1ReplayWorker` replay of recorded A (433.92 MHz ISM) in the UI; artifact run includes A/B/C + live L1–L3 | 6 bursts detected/triaged in 7.1 s replay; queue rows/status histories; max 2,433.75 ms across 22 bursts in the full artifact run |
| 9 | R1 per-model evidence + symbol-rate candidates | same replay + artifact inspection | 1D ResNet / 2D CNN / Fusion table populated; XGBoost-ranked symbol-rate candidates; 22/22 bursts carry all evidence blocks |
| 10 | R1 live RF evidence (L1–L3) | `SHOW EVIDENCE` on live L2 (real desktop/offscreen run) | LIVE SDR 10.000 MHz loads acquisition/waveform; R1.4 banner discloses remote public KiwiSDR, not local RTL-SDR |
| 11 | R2 official artifact display | real workspace load of `r2_benchmark_official.json` | R2.1/R2.2/R2.3/R2.4 VERIFIED; all sections, graphs, tables and provenance render |
| 12 | R2 quick diagnostic in background | clicked `RUN QUICK DIAGNOSTIC` in offscreen real-widget run | ~92 s with K=48/gated search; progress completed 33/33, CRC updates, no freeze; clearly marked **QUICK DIAGNOSTIC — NOT OFFICIAL**; official artifact untouched; `LOAD VERIFIED RESULTS` returns to official run |
| 13 | R2 single-capture success demo | clicked `RUN BLIND ANALYSIS` → `REVEAL REFERENCE RESULT` (CASE S, cap_0001) | blind ~11–18 s, reveal ~2 s; QPSK→QPSK, CRC PASS, payload `39574c4171386545` exact; CFO +1,246.9 Hz; Top-1 failed, rescued by beam rank 3; reference hidden before reveal |
| 14 | R2 difficult-capture demo | `LOAD DIFFICULT CASE` (CASE D, cap_0003) → run → reveal | 4-ASK @ 0 dB; 48 candidates evaluated; no CRC-verified winner; failure shown honestly; payload not substituted |
| 15 | Detailed results dialog | `VIEW DETAILED RESULTS` with modal `exec` stubbed in test | dialog constructs/opens without error; capture table + candidate evidence available |
| 16 | JSON/CSV export | UI export helpers to `.cache/` paths | JSON 3,059,072 bytes; CSV 2,132,530 bytes; both written successfully |
| 17 | Evidence inspect buttons | overview/evidence `INSPECT EVIDENCE` on R1.1/R1.4/R2.1/R2.3/R2.4 (modal `exec` stubbed) | dialogs construct from real artifact details; no dead buttons |
| 18 | R2 top-K/accuracy visual sanity | screenshots of final UI + artifact recomputation | accuracy-vs-SNR plots percentages; macro-F1 85.14%; Top-K K=48, avg per-capture latency 111.9→1,505.6 ms; R2.3 per-modulation bars all ≥80% |
| 19 | R2.3 recovery improvement verification | official run + 22/22 independent recomputation | 9/9 modulations ≥80% at SNR≥12 dB; overall 148/162 = 91.36%; 8 CRC-fail + 6 frame-not-found retained; 0 false positives; 0/18 OOD CRC passes |
| 20 | Receiver regression checks | true-mod/true-baud diagnostic + full pytest (below) | true-baud CRC counts: BPSK 18, QPSK 17, 8PSK 15, 2-FSK 18, 4-FSK 18, MSK 18, 16QAM 17, OOK 17, 4-ASK 16 (of 18 at SNR≥12) |

## Tests not executed (outside R1/R2 scope)

`phase2/tests/test_r3_reporting.py` and `phase2/tests/test_r4_security.py` come from the
R3/R4 work on the base branch and require optional packages not installed in this
environment (`reportlab`, `jinja2` partially, `fastapi`, `bcrypt`, `PyJWT`). An install
attempt stalled on the network. They are unrelated to the R1/R2 Mentor Connect 02
demonstration and are not required by `start_mentor_demo.ps1`; no R1/R2 test depends on
them. With those two modules excluded, the complete GUI + Phase-2 suite passes (41 tests).

## Known test-machine warnings

- sklearn 1.7.2 unpickling models trained with 1.8.0 emits `InconsistentVersionWarning`
  for the auxiliary RandomForest support model; it runs and is only used as RF-family
  support, not for the reported accuracy/CRC numbers.
- Offscreen Qt runs print `QFontDatabase: Cannot find font directory` / OpenGL warnings;
  the real desktop launch is unaffected. The one-command startup and desktop screenshot
  were verified on the real Windows display.
