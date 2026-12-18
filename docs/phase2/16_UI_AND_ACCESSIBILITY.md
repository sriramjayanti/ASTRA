# ASTRA — UI, Multilingual & Accessibility Architecture (R5)

**Dual-Surface Shared-Backend Design:**
1. **Desktop Workstation (`astra_gui/`):** Existing PySide6 + PyQtGraph 3D workstation, upgraded to consume `en`/`te`/`hi` translation bundles, audio/voice cues, and 5-step onboarding, plus `closeEvent` worker shutdown.
2. **Responsive Mobile/Web Companion (`phase2/web/`):** Vanilla HTML5/CSS3/JS served directly by FastAPI, designed **mobile-first at `360px` width** (`0px` horizontal overflow), passing **Lighthouse Accessibility >= 90**, and using the browser **Web Speech API (`te-IN`, `hi-IN`, `en-IN`)** + Web Audio API buzzer cues.

---

## 1. Consolidated Screen Architecture (8 Focused Views)

To avoid bloat within 48 hours, all 25 required workflows map cleanly into **8 consolidated views**:
1. **Login & Onboarding Modal**: Role login (`analyst`/`admin`), language switch (`EN` / `తెలుగు` / `हिन्दी`), replayable `<=5`-step interactive tour.
2. **Live Triage & Acquisition**: Live RTL-SDR / OTA replay / File upload, burst timeline, `<10s` Path A cards.
3. **Signal Analysis Workspace**: Spectrum/Spectrogram, Constellation, Sync & Modulation/Baud Top-K charts, explicit status badges (`VALIDATED`, `PARTIAL`, `UNVERIFIED`, `UNKNOWN`, `FAILED`).
4. **Candidate & Explainability Inspector**: Candidate comparison table with exact `rejection_reason` and natural-language reasoning.
5. **Bitstream & Payload Recovery**: `SYNC`/`HEADER`/`PAYLOAD`/`CRC` color-coded frame strip + hex/ASCII payload (masked/gated by role & validation state).
6. **Batch & Analyst Reports**: 50-capture batch runner, summary table, HTML/PDF report download, SigMF export.
7. **Benchmark Dashboard**: Accuracy-vs-SNR, CRC-vs-SNR, Top-1 vs Top-K beam comparison.
8. **Administration & Audit**: User/role management and append-only audit log viewer (`admin` only).

---

## 2. Accessibility & Multilingual Guarantees

- **Zero Hardcoded English:** All UI labels, status badges, error alerts, and onboarding steps resolve via `phase2/locales/{en,te,hi}.json` (`i18n.t(key)`).
- **Language-Independent Alerts:** Every alert pairs **Icon + Color (WCAG AA >= 4.5:1) + Audible Tone/Voice (`te-IN` / `hi-IN` / `en-US`)** so analysts and students understand alerts without reading.
- **360px Responsive & Keyboard Navigable:** CSS Grid/Flexbox single-column collapse below `640px`, minimum `44×44px` touch targets, `:focus-visible` outlines, semantic landmarks (`<main>`, `<nav>`, `aria-live="polite"`).
