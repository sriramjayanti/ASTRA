# HWA26-WM33 | Final documentation audit

This audit describes the generated documentation package and its verification status. It is intentionally conservative: unresolved external, host-specific or out-of-scope checks are listed as limitations, not hidden.

## Package

- PDF: `HWA26-WM33_docs.pdf` — **61 pages**, A4 portrait, embedded Nirmala UI (Telugu/Hindi) and Segoe UI / Consolas fonts.
- DOCX: `HWA26-WM33_docs.docx` — editable source, A4, same figure/table content.
- Figures: **38** — 14 application screenshots, 14 quantitative graphs, 9 diagrams, 1 waveform-evidence figure.
- Tables: **9**.
- Report pages: **61** (the brief recommends approximately 40–60 pages; the final document is one page over that approximate range).
- PDF bookmarks: heading outline available; clickable TOC entries use internal bookmarks and are verified by annotations.
- Source: `DOCUMENTATION_SOURCE.md`; evidence index: `EVIDENCE.md`; figure index: `SCREENSHOT_INDEX.md`.

## Requirement coverage

- **PARTIAL**: 1 of 24
- **SUPPORTED BY STORED EVIDENCE**: 3 of 24
- **VERIFIED**: 17 of 24
- **VERIFIED (clean-profile limitation)**: 1 of 24
- **VERIFIED (remote SDR limitation)**: 1 of 24
- **VERIFIED (remote)**: 1 of 24

All 24 technical checks are addressed. **20 are VERIFIED**, **3 are SUPPORTED BY STORED EVIDENCE** (R3.4 external-reader gap, R5.2 native-voice host gap, R5.3 internal-only accessibility audit), and **1 is PARTIAL** (R5.1 legacy Workstation localisation). No requirement is marked UNVERIFIED or FAILED. The status definitions are in the report and EVIDENCE.md.

## Verification evidence

- Release suite at code commit 33a83dc: **91 passed**, 0 failed, 0 skipped, 27 warnings; runtime 20m09s. Final tag 6abe55b collects **92 tests**; the added R5 test passed separately; a full 92-test rerun was not completed.
- Phase-2 production coverage: **75.18%** (5,351 statements; tests excluded), exceeding the 60% NFR target; GUI source 27.77% is reported separately.
- Performance: 1,000,000 complex samples at 1 MS/s, CPU, **22.69 s**, CRC_PASS; earlier local run 19.69 s.
- R1: 3 recorded OTA + 3 live remote KiwiSDR streams, 22 bursts, 22/22 triaged, max 2,433.75 ms.
- R2: 324 signal + 18 OOD, seed 20261219; fusion 93.06% ≥10 dB; Top-48 148/162 = 91.36% ≥12 dB; Top-1 29/162 = 17.90%; +73.46 pp; 0 false positives.
- R3: verified `cap_0001` report/frame; 50 OTA slices processed with 0 errors and 0 frames; 50-signal blind GUI batch 16→42 CRC passes after fallback, 42/42 exact, 0 false positives.
- R4: bcrypt/JWT, 403/422/429 and audit exercised through the real FastAPI app; admin audit view captured.
- R5: language switch and onboarding verified; desktop audit 18/18 checks, 100/100, 0 critical at 360 px; native te/hi TTS not available on host.

## Missing or deferred evidence

- Official Lighthouse/Accessibility Scanner report for the native desktop UI (Lighthouse is a web tool; the custom audit is the substitute).
- Native Telugu/Hindi speech output (host has only en-US SAPI voices).
- Third-party SigMF reader/reopen verification.
- Clean-profile installer run and local Docker / hosted GitHub Actions run.
- Final 4–6 minute demo video and requirement-level timestamps.
- Legacy Workstation screen localisation.
- R5.1 completion (legacy Workstation) and R5.2/R5.3 external confirmation.

## Broken links / source checks

- All report source paths are repository-relative; no personal absolute path is used in the report.
- `EVIDENCE.md` and `SCREENSHOT_INDEX.md` are generated from the same figure/table registry as the report. Links inside the report use artifact paths under `docs/`, `outputs/`, `verification/` and `astra_*`/`phase2/`.
- The final PDF was scanned for personal tokens (`srira`, `C:\Users`, team/college identifiers) and none were found in text; screenshots were captured from the application window without taskbar or personal desktop context.
- The current R2 official artifact is used for all headline numbers; the older 315-capture saved GUI view is not used for headline claims.

## Anonymity and metadata

- Official team code only: **HWA26-WM33**.
- PDF/DOCX title, author, subject and keywords use the team code. No individual author, email, team name, institution, member name or personal account is included.
- No passwords, JWT tokens, environment values, private keys or personal desktop content are included.
- Repository URL/owner identifiers are not displayed in the report; paths are repository-relative.

## Remaining submission risks

1. **R5.1 is partial** because the legacy Workstation canvas is English-only; the reference R1–R4 screens and login are localised. This is the largest requirement gap.
2. **R5.2/R5.3 external confirmation** is not available on this host; the report states the internal audit and voice fallback rather than claiming a native-voice or third-party score.
3. **R3.4 external reader** is not installed; the internal SigMF round-trip is verified but not a second implementation.
4. **NFR.4 clean-profile and Docker/CI** were not independently executed; the local Windows start script and health preflight passed.
5. **Final video/timestamps** are pending. The report leaves them explicitly pending rather than inventing times.
6. **R2 fallback module coverage** is low (10% in the late release run); additional tests are recommended before production hardening.

## Page/figure/table verification

- All 61 pages rendered successfully through LibreOffice; selected representative pages (cover, document control, TOC, lists, architecture, R1, R2, R3, R4, R5, NFR, traceability matrix, glossary) were visually inspected at 100–200 dpi. Programmatic checks cover page count, TOC annotations, bookmarks, embedded fonts and metadata.
- Page/table references in the final PDF were generated by a PDF-outline and caption pass; the page map is stored in `.cache/page_map.json`.
- The report page count in the footer should be checked once more after any final regeneration; this audit should be read with the footer count in the delivered PDF.
