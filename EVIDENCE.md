# HWA26-WM33 | ASTRA Phase-2 evidence index

Release baseline: **Git commit `33a83dc` (tag `phase2-final`)**. 
This index combines the implementation, tests, measured artifacts, report figures and page references for all 24 technical checks. 
Video timestamps remain pending because the final four-to-six-minute demo video was not available for timestamping. 
Links are repository-relative. Status vocabulary: VERIFIED, SUPPORTED BY STORED EVIDENCE, PARTIAL, FAILED, UNVERIFIED.

| ID | Acceptance check (abridged) | Source | Test / verification | Actual result | Evidence artifact | Screenshot | Doc page | Video | Status |
|---|---|---|---|---|---|---|---|---|---|
| R1.1 | Low-cost SDR or declared recorded OTA feeds ASTRA in near real time | `astra_gui/src/widgets/r1_triage_tab.py`; `phase2/sources/kiwisdr_client.py`; `phase2/sources/ota_sigmf_source.py` | R1 evidence runner; three OTA replays and three live KiwiSDR streams; replay pacing; source labels | 3 OTA replays (192/128/43.75 kHz) + 3 live KiwiSDR streams; no local RTL-SDR | `outputs/mentor_demo/r1_measurements.json`; `docs/mentor_demo/R1_EVIDENCE.md` | [Figure 19](docs/final/screenshots/fig_r1_live_triage.png) | 34 | Pending | VERIFIED (remote SDR limitation) |
| R1.2 | Bursts detected automatically and queued without manual cropping | `phase2/streaming/burst_queue.py`; `r1_triage_tab.py` | `phase2/tests/test_r1_streaming_triage.py::test_ring_buffer_and_streaming_burst_detector_no_manual_crop`; R1 artifact 22 bursts | 22 detected, 22 queued, 0 dropped, max queue depth 2 | R1 artifact; waveform figure | [Figure 21](docs/final/figures/fig_r1_bursts.png) | 34 | Pending | VERIFIED |
| R1.3 | Modulation, symbol rate, CFO, SNR within 10 s | `r1_triage_tab.py`; `phase2/triage/rapid_triage.py`; `phase2/mentor_demo/r1_engine.py` | R1 evidence timing; 22/22 under 10 s; max capture-to-triage 2,433.75 ms | 22/22 within 10 s; max 2,433.75 ms capture→triage; mean 1,129.36 ms | `r1_measurements.json`; latency sheet | [Figure 11](docs/final/figures/fig_r1_latency.png) | 34 | Pending | VERIFIED |
| R1.4 | At least three different real transmissions processed live | `phase2/sources/kiwisdr_client.py`; `phase2/mentor_demo/r1_engine.py` | R1 live transmission artifact; L1/L2/L3 distinct frequencies, windows, hashes; recorded A/B/C separate | 3 live remote KiwiSDR transmissions; 3 recorded OTA replays separate | R1 live transmission artifact | [Figure 10](docs/final/figures/fig_r1_waveforms_evidence.png) | 34 | Pending | VERIFIED (remote) |
| R2.1 | ≥300 synthetic impaired captures, 8+ modulations, 0–20 dB, fixed seed, separate GT | `phase2/mentor_demo/r2_benchmark.py`; `outputs/mentor_demo/r2_benchmark_official.json` | R2 official artifact; 324 + 18 OOD; 9 modulations; six SNR levels; seed 20261219; dataset hash | 324 + 18 OOD; 9 modulations; 0–20 dB; seed 20261219; GT separate | `outputs/mentor_demo/r2_benchmark_official.json`; hash | [Figure 15](docs/final/figures/fig_r2_dataset_design.png) | 30 | Pending | VERIFIED |
| R2.2 | Modulation accuracy ≥90% at SNR ≥10 dB with vs-SNR curve | `astra_fusion`; `r2_benchmark.py`; `astra_cli/analyze.py` | R2 artifact classification; fusion 201/216 = 93.06%; curve; ResNet1D/CNN comparison | Fusion 93.06% ≥10 dB; Top-3 100%; ResNet1D 92.59%; CNN 83.80% | R2 artifact `classification` | [Figure 13](docs/final/figures/fig_r2_accuracy_vs_snr.png) | 37 | Pending | VERIFIED |
| R2.3 | End-to-end CRC pass per modulation ≥80% at SNR ≥12 dB | `phase2/mentor_demo/r2_benchmark.py`; `phase2/receiver/recovery_pipeline.py` | R2 artifact recovery; Top-48 148/162; 9/9 modulation thresholds; OOD 0 false passes | Top-48 148/162 = 91.36% ≥12 dB; 9/9 modulations ≥80%; 0 false positives | R2 artifact `recovery` | [Figure 18](docs/final/figures/fig_r2_crc_per_modulation.png) | 37 | Pending | VERIFIED |
| R2.4 | Top-K compared with Top-1; report improvement | `r2_benchmark.py`; `eval`/artifact | Same-capture Top-1 vs Top-48: 29/162 vs 148/162; +73.46 pp; 119 rescued | Top-1 29/162 vs Top-48 148/162; +73.46 pp; 119 rescued; K=48 | R2 artifact `topk` | [Figure 22](docs/final/figures/fig_r2_top1_topk_per_mod.png) | 37 | Pending | VERIFIED |
| R3.1 | Each capture exports report with spectrum, constellation, chosen parameters, rejection reasons | `phase2/reporting/report_generator.py`; `r3_reports_tab.py` | `test_r3_report_html_pdf_and_sigmf_roundtrip`; real `cap_0001` HTML/PDF; UI screenshot | HTML/PDF report produced from real `cap_0001`; plots, parameters, rejection reasons | `docs/r3_demo/verified_capture/cap_0001_report.*` | [Figure 23](docs/final/screenshots/fig_r3_reports.png) | 38 | Pending | VERIFIED |
| R3.2 | Recovered payloads with detected SYNC/HEADER/PAYLOAD/CRC structure | `report_generator.py`; `bitstream_transformer`; `r3_reports_tab.py` | `cap_0001` payload/CRC; frame regions; R3 UI; no fabricated regions | Payload `39574c4171386545`, CRC `0xB33A`, SYNC at bit 13; 8-byte payload | R3 verified capture; UI | [Figure 24](docs/final/screenshots/fig_r3_frame_structure.png) | 38 | Pending | VERIFIED |
| R3.3 | Batch mode processes 50 captures and produces a summary table | `phase2/reporting/batch_runner.py`; `r3_reports_tab.py` | `test_r3_batch_50_captures`; real OTA 50-slice batch; 50-signal GUI fallback batch 42/50 | 50 OTA slices processed 0 errors, 0 frames; same-size GUI set 16→42 CRC with fallback | `docs/r3_demo/batch_50_output`; `docs/exports/batch_50_r2fallback_20261220` | [Figure 26](docs/final/figures/fig_r3_fallback_total.png) | 38 | Pending | VERIFIED |
| R3.4 | Results save in SigMF-compatible metadata, reopenable | `phase2/reporting/sigmf_export.py`; `test_r3_reporting.py` | Internal `export_sigmf`/`load_sigmf` round-trip; no second-party reader installed | SigMF cf32_le + metadata; internal round-trip at 4096 samples / 192 kHz | `phase2/reporting/sigmf_export.py`; tests | — | 38 | Pending | SUPPORTED BY STORED EVIDENCE |
| R4.1 | Login with analyst/admin; role checks and 403 | `phase2/security/auth.py`; `phase2/api/server.py`; `rbac.py`; `r4_access_tab.py` | `test_r4_security.py::test_r4_rbac_403_validation_and_audit`; GUI test; screenshots | Analyst 403 on admin/audit endpoints; admin 200; GUI role state | R4 tests; analyst/admin screenshots | [Figure 28](docs/final/screenshots/fig_r4_analyst.png) | 41 | Pending | VERIFIED |
| R4.2 | Inputs validated; endpoints rate-limited 429; errors do not crash | `phase2/api/server.py`; `phase2/security/rate_limit.py`; `r4_access_tab.py` | 422 path traversal; 429 login limiter; `test_r4_rbac_403_validation_and_audit`; GUI test | 422 path traversal; 429 login limiter; GUI survives | `test_r4_security.py`; rate-limit screenshot | [Figure 29](docs/final/screenshots/fig_r4_rate_limit.png) | 41 | Pending | VERIFIED |
| R4.3 | Capture/payload protected; passwords hashed; secrets in .env; sensitive fields omitted | `phase2/security/auth.py`; `phase2/api/server.py`; `r4_access_tab.py`; `.env.example` | bcrypt/JWT tests; response field checks; payload gating; audit redaction | bcrypt/JWT; secrets `.env`; response fields redacted; payload gated | R4 tests; audit; code | [Figure 27](docs/final/screenshots/fig_login_english.png) | 41 | Pending | VERIFIED |
| R4.4 | Critical actions in audit log with user/time/action; admin-only | `phase2/security/audit_log.py`; `phase2/api/server.py`; `r4_access_tab.py` | Admin view; real JSONL audit; analyst 403 | Audit rows with user/UTC time/action/status; admin-only | `docs/r4_demo/audit_log.jsonl`; UI | [Figure 31](docs/final/screenshots/fig_r4_audit.png) | 41 | Pending | VERIFIED |
| R5.1 | All desktop screens in EN/TE/HI with a switch | `astra_gui/i18n/*.json`; `astra_gui/src/core/i18n.py`; `login_screen.py`; `r1_triage_tab.py` etc. | Language switch tests; login/R1–R4 screenshots; legacy Workstation remains English | EN/TE/HI login and R1–R4; legacy Workstation English | `astra_gui/i18n`; screenshots | [Figure 32](docs/final/screenshots/fig_r1_telugu.png) | 45 | Pending | PARTIAL |
| R5.2 | Alerts clear without reading: icons, colours, buzzer/voice | `main_window.py`; `astra_gui/src/core/voice.py`; alert banner | R5 test; visible banner and Voice control; SAPI fallback verified; native te/hi voice unavailable | Visual icon/colour banner; Voice control; native te/hi voice unavailable; SAPI fallback | `voice.py`; R5 screenshot | [Figure 20](docs/final/screenshots/fig_r1_preset_triage.png) | 45 | Pending | SUPPORTED BY STORED EVIDENCE |
| R5.3 | 360 px without horizontal scrolling; Lighthouse/Scanner ≥90 or no critical issues | `main_window.py`; `mobile_table.py`; `theme_manager.py`; responsive helpers | `scripts/audit_r5_accessibility.py`; 18/18, 100/100; no official web Lighthouse on native desktop | 360 px: 18/18 checks, 100/100, 0 critical; no horizontal scroll | `docs/r5_demo/accessibility_audit.txt` | [Figure 36](docs/final/screenshots/fig_r1_telugu_360.png) | 45 | Pending | SUPPORTED BY STORED EVIDENCE |
| R5.4 | First-run onboarding at most 5 steps, replayable | `astra_gui/src/widgets/onboarding_dialog.py`; `main_window.py` | R5 tests; screenshot; first-run/replay persistence | Five-step tour, auto-show/replay, persistence; tests | `test_r5_i18n_accessibility.py`; onboarding screenshot | [Figure 35](docs/final/screenshots/fig_onboarding_telugu.png) | 45 | Pending | VERIFIED |
| NFR.1 | 1 s at 1 MS/s fully analysed under 30 s on CPU | `scripts/perf_r5_1msps.py`; `astra_cli/analyze.py` | Verification run 22.69 s; earlier 19.69 s; CRC_PASS; 1,000,000 samples | 1 MS/s, 1,000,000 samples, CPU, 22.69 s | `verification/run_20261220_113623/cpu_performance.txt`; perf plot | [Figure 37](docs/final/figures/fig_nfr_performance.png) | 49 | Pending | VERIFIED |
| NFR.2 | Automated tests cover Phase-2 code ≥60% and run with one command | `tests/`, `astra_gui/tests/`, `phase2/tests/`; `coverage.ini` | 91/91 full run at 33a83dc; 92 tests collected at 6abe55b; added R5 test passes; Phase-2 production 75.18%; GUI 27.77% separately | 91/91 full run at 33a83dc; 92 tests collected at 6abe55b; added R5 test passes; Phase-2 production 75.18%; GUI 27.77% | `verification/release_coverage.json`; test log | [Figure 38](docs/final/figures/fig_nfr_coverage.png) | 49 | Pending | VERIFIED |
| NFR.3 | At least one end-to-end/integration main-flow test | `test_gui_stage_integration.py`; `test_r1_r4_ui.py`; `test_r3_reporting.py` | `test_30_full_stage_1_to_15_integration_demo`; R4 login/403/429 GUI; 92 passed | Named integration tests passed in the full 91-test run; final R5 test passes separately | `test_gui_stage_integration.py`; `test_r1_r4_ui.py` | — | 49 | Pending | VERIFIED |
| NFR.4 | One-command setup and README with run/env/test commands | `start_astra_r5.cmd`; `start_astra_r5.ps1`; `README.md`; `requirements.txt`; `.env.example` | Setup/install health check; start-script test; README review; dependency advisory chardet recorded | Start script + README; health preflight PASS; dependency advisory recorded | `start_astra_r5.cmd`; `README.md`; verification logs | — | 49 | Pending | VERIFIED (clean-profile limitation) |

## Reproduction commands

```powershell
.\.venv\Scripts\python.exe -m pytest tests astra_gui/tests phase2/tests -q
.\.venv\Scripts\python.exe scriptsudit_r5_accessibility.py
.\.venv\Scripts\python.exe scripts\perf_r5_1msps.py
.\.venv\Scripts\python.exe scripts\generate_gui_test_50.py
.\.venv\Scripts\python.exe scripts\compare_gui_test_results.py --batch docs/exports/batch_50_r2fallback_20261220/batch_summary.json --ground-truth outputs/gui_test_50/ground_truth/ground_truth.json --out outputs/gui_test_50/comparison_r2fallback
```

The full suite report at code commit 33a83dc: **91 passed, 0 failed, 0 skipped** (20m09s, 27 warnings). The final tag 6abe55b adds one R5 test; **92 tests are collected** and the added R5 test passed (9 R5 tests). A complete 92-test rerun was not completed before this report. 
Phase-2 production statement coverage: **75.18%**; GUI source: **27.77%** (reported separately). 
Independent R2 artifact: 324 signal captures plus 18 OOD controls; Top-48 CRC 148/162 = 91.36% at SNR ≥12 dB; 0 false positives. 
R3 50-signal blind GUI fallback: 16/50 → 42/50; all 42 payloads exact; 0 false positives. 
R1 reference: 22 bursts detected/triaged; max capture-completion-to-triage 2,433.75 ms; 3 recorded OTA + 3 live remote KiwiSDR streams.

## Status counts

- **PARTIAL**: 1
- **SUPPORTED BY STORED EVIDENCE**: 3
- **VERIFIED**: 17
- **VERIFIED (clean-profile limitation)**: 1
- **VERIFIED (remote SDR limitation)**: 1
- **VERIFIED (remote)**: 1

## Standing limitations / missing evidence

- R5.1: R1–R4 and login/onboarding are localised; the legacy advanced Workstation canvas remains English.
- R5.2: visual alerts and voice control are implemented; the build host has only en-US SAPI voices, so native Telugu/Hindi speech was not heard.
- R5.3: the desktop-equivalent audit is 100/100 (18/18 checks); no official web Lighthouse or Accessibility Scanner score was produced for a native PySide6 UI.
- R3.4: SigMF round-trip uses the project's own writer/reader; a third-party SigMF reader was not installed.
- NFR.4: the Windows one-command start script and health check were exercised; a clean Windows profile, local Docker run and hosted GitHub Actions run were not independently rerun for this report.
- Final 4–6 minute demo video and requirement-level timestamps: pending.
- R2 GUI saved-view legacy 315-capture display is not used for headline numbers; the official 324-capture artifact is used.
