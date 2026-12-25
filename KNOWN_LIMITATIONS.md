# ASTRA — Known Limitations (`HWA26-WM33`)

Back to [`README.md`](README.md) · Future plans: [`FUTURE_WORK.md`](FUTURE_WORK.md)

1. **16-class head vs. 10 locked benchmark classes:** `ResNet1DV2` and `SpectrogramCNN2DV2` retain a `16`-class output schema (`modulation_classes_v2_16`), but the latest fine-tuning run targeted `10` locked classes (`BPSK`, `QPSK`, `8PSK`, `2-FSK`, `4-FSK`, `MSK`, `16QAM`, `OOK`, `4-ASK`, `UNKNOWN`). The remaining `6` classes (`16PSK`, `DQPSK`, `32QAM`, `64QAM`, `256QAM`, `8-ASK`) are not part of the Locked-10 benchmark.
2. **Public OTA protocols unframed:** External standards (AX.25, FT8, PSK31, RTTY, ADS-B, LoRa) are not link-layer decoded yet; ASTRA reports `FRAME_NOT_FOUND` or `Estimated (Unverified)` CNN-Transformer regions instead of fabricating CRC passes.
3. **Low-SNR degradation (0–5 dB):** Fusion Top-1 drops to `64.81%` (0 dB) and `66.67%` (5 dB), though Fusion Top-3 retains `83.33%`–`85.19%`.
4. **No local SDR hardware:** Live SDR reception uses remote public KiwiSDR receivers over `wss://` (availability depends on third-party stations).
5. **Host-dependent TTS voices:** Native `te-IN`/`hi-IN` pronunciation requires Windows language voice packs; otherwise chime + romanized SAPI fallback is used.
6. **Desktop audit vs. browser Lighthouse:** Because ASTRA is a native PySide6 desktop app, `scripts/audit_r5_accessibility.py` provides the desktop equivalent check (contrast, accessible names, 360 px scroll, mobile cards, onboarding).
7. **Bypassed/offline ML artifacts:** `LearnedFusionMLP` (`43.33%` val) is bypassed in favor of `weighted_probability`. `pipeline_scorer_xgb` and `random_forest_support.joblib` (missing `ASK`/`32QAM` mapping) are not active in the primary runtime ranking path.
