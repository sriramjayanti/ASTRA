# R5 — Telugu/Hindi, Voice Alerts, 360px Layout and Replayable Onboarding

**Scope:** PySide6 desktop implementation of the R5 reference (R1–R4 white
workstation), without changing the ML/DSP/recovery pipelines.

## Requirement mapping

| R5 check | Implementation / evidence | Result |
|---|---|---|
| **1. All R5 screens in English, Telugu and Hindi; language switch; no hard-coded English on the main screens** | `astra_gui/i18n/{en,te,hi}.json` + `astra_gui/src/core/i18n.py`. Header `EN | తెలుగు | हिन्दी` buttons call `I18nManager.set_language`, which persists the choice and recursively refreshes labels, buttons, placeholders, combo items, table headers/cells and active-screen content. R1–R4 navigation, headings, buttons, forms, status badges, CRCs, captions and alerts are translated; the UI does not rebuild tabs, so R4 session and R3 active data survive. | **VERIFIED** |
| **2. Clear alerts without reading: icon, colour, buzzer/voice cue** | Global alert banner with `✓`/`!`/`✕` icon and semantic colour; voice toggle in the header. Cues fire on R1 burst/triage, R3 Batch-50 completion and R4 403/429. `VoiceService` uses Qt native TTS when voices exist and otherwise Windows SAPI (romanised speech string for te/hi) plus a subtle chime. | **VERIFIED** |
| **3. 360px phone width, no horizontal scrolling, accessibility** | Below 760px the top nav collapses to fixed bottom `R1–R4` tabs; pair grids stack; every wide table is replaced by stacked key-value cards (`mobile_table.py`); controls get 44px tap targets and shrinkable size policies. `scripts/audit_r5_accessibility.py` reports **17/17 checks, 100/100 score, 0 critical issues**: no horizontal scrollbar on all 4 tabs at 360px, every button named, WCAG AA contrast 4.76–13.77:1, 0 undersized buttons. | **VERIFIED** |
| **4. First-run onboarding ≤ 5 steps, replayable** | `onboarding_dialog.py`: exactly 5 steps, Back/Next/Skip/Finish, translated EN/TE/HI; auto-shown on first normal launch (stored in `.astra_r5_state.json`), replayable from header `? Tour`. | **VERIFIED** |

## Artifacts

| File | What it shows |
|---|---|
| [`docs/r5_demo/ui_r5_telugu_desktop.png`](ui_r5_telugu_desktop.png) | White R1 screen in Telugu: translated navigation, headings, forms, status, voice/tour header controls |
| [`docs/r5_demo/ui_r5_telugu_360.png`](ui_r5_telugu_360.png) | Telugu screen at 360 logical px: compact header, bottom R1–R4 bar, wrapped controls, mobile cards |
| [`docs/r5_demo/ui_r5_onboarding_telugu.png`](ui_r5_onboarding_telugu.png) | 5-step onboarding (step 1 / 5) in Telugu |
| `astra_gui/i18n/en.json`, `te.json`, `hi.json` | Translation catalogs |
| `astra_gui/src/core/i18n.py` | Language manager / recursive refresh |
| `astra_gui/src/core/voice.py` | TTS + fallback chime / SAPI |
| `astra_gui/src/widgets/onboarding_dialog.py` | 5-step tour |
| `astra_gui/src/widgets/mobile_table.py` | Wide-table → stacked-card conversion |
| `scripts/audit_r5_accessibility.py` | 360px + accessibility audit (100/100) |
| `astra_gui/tests/test_r5_i18n_accessibility.py` | 4 R5 tests |

## Measured verification

- **Full verification command:** `26 passed` (`astra_gui/tests` + R3/R4/CRC backend tests,
  4m34s); **GUI-only:** `20 passed`, including the 4 new R5 tests.
- **R5 new-code coverage:** `78%` across `i18n.py`, `r5_state.py`, `voice.py`,
  `mobile_table.py`, `onboarding_dialog.py` (i18n 86%, r5_state 88%, mobile_table 91%,
  onboarding 89%, voice 36% because speech is intentionally suppressed in offscreen tests).
- **NFR performance (CPU):** 1-second capture at 1 MS/s → analysis **19.69 s**, CRC_PASS,
  target < 30 s. Run `scripts/perf_r5_1msps.py`.
- **NFR accessibility:** 17/17 checks, **100/100**, 0 critical issues at 360px.
- **No horizontal scroll:** QScrollArea horizontal maximum = `0` on R1, R2, R3, R4 at 360px.

## MC-4 demo checklist

1. Launch: `.\start_astra_r5.cmd` (or `.\.venv\Scripts\python.exe -m astra_gui.main`).
2. Onboarding appears (5 steps); click through / **Skip**. Click `? Tour` later to replay.
3. Header → **తెలుగు**. Navigation and all R1–R4 screen labels switch to Telugu.
4. R4 → sign in as analyst (`Analyst!2026` from `.env`). The 403 alert banner/voice cue fires.
   R1 → choose **Preset A (cap_0001)** → Start Replay; burst/triage completes and speaks.
   R3 → Batch-50 → completion banner/voice cue.
5. Resize the window to 360 px: bottom R1–R4 navigation, stacked cards, no horizontal scroll.
6. Click `? Tour` to replay onboarding; switch `EN` / `हिन्दी` to show the other languages.
7. Run checks:
   ```powershell
   .\.venv\Scripts\python.exe -m pytest astra_gui/tests -q
   .\.venv\Scripts\python.exe scripts\audit_r5_accessibility.py
   .\.venv\Scripts\python.exe scripts\perf_r5_1msps.py
   ```

## Honest limitations

- **Native voice availability is host-dependent.** This Windows machine has only
  `en-US` SAPI voices (Qt exposes no te-IN/hi-IN voices). `VoiceService` attempts
  native Qt voices first; because none are installed, te/hi cues use a romanised
  speech string through SAPI plus the chime. Install Telugu/Hindi Windows language
  voices to hear native pronunciation.
- **Lighthouse is a web tool.** For the PySide6 desktop app the equivalent
  automated audit (`audit_r5_accessibility.py`) checks 360px horizontal scroll,
  accessible names, mobile cards, onboarding and WCAG AA contrast; it reports
  100/100 with 0 critical issues. It is not a browser Lighthouse score.
- **Legacy Workstation canvas:** the R1–R4 reference screens are fully localized.
  The legacy advanced Workstation canvas is retained for compatibility but its
  deep technical labels are not part of the R5 reference surfaces.
- **R1 source metadata strip** still contains technical values/filenames (Fs, kHz,
  Fc, MHz) and a few English technical acronyms (CFO, SNR, QPSK); those are
  intentional RF units/acronyms, not untranslated headings.
