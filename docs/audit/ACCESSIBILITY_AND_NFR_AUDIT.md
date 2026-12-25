# ASTRA — Accessibility & NFR Audit (`HWA26-WM33`)

Back to [`README.md`](../../README.md) · Results: [`../../RESULTS.md`](../../RESULTS.md)

- **Desktop accessibility audit (`scripts/audit_r5_accessibility.py`):** **`100.0/100` (`18/18` checks, `0` critical issues)**.
  - Contrast: body `13.77:1`, muted `4.76:1`, success `5.34:1`, warning `5.15:1`, error `5.84:1`, primary button `10.35:1`.
  - 360 px horizontal scroll: `0` on all 4 tabs; stacked mobile cards & bottom R1–R4 bar active.
  - Localization: Telugu (`R1 లైవ్ ట్రయాజ్`) & Hindi (`R1 लाइव ट्रायाज`) verified live.
  - Onboarding: `TOTAL_STEPS=5`, replayable via `? Tour`.
- **NFR summary:** `1 s @ 1 MS/s` CPU = `0.898 s` triage / `19.69 s` full (`< 30 s`); `phase2` coverage = **`79%`** (`35/35` passed).
- *Note:* Because ASTRA is a native PySide6 desktop app, this audit is the desktop equivalent of Lighthouse/Accessibility Scanner.
