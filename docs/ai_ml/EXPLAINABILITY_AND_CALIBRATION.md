# ASTRA — Explainability & Calibration (`HWA26-WM33`)

Back to [`README.md`](../../README.md) · Fusion: [`DL_AND_NN_ARCHITECTURES.md`](DL_AND_NN_ARCHITECTURES.md)

- **Temperature scaling:** `temperature_1d = 1.5`, `temperature_2d = 1.5` applied before weighted probability fusion (`0.65` / `0.35`).
- **Candidate rejection evidence:** Every candidate in the `K=48` beam records `modulation`, `symbol_rate_hz`, `sps`, `sync_found`, `evm_percent`, `crc_passed`, and human-readable `reason` (e.g., `No sync word match within Hamming tolerance`).
- **Decision thresholds (`fusion_config.yaml`):** `confirmed: 0.85` (with margin `0.20`), `estimated: 0.50`, `possible: 0.30`.
- **Honest uncertainty:** Unknown/OOD signals are mapped to `UNKNOWN` (`18/18` rejected in R2 official). Unframed OTA bursts without a CRC match are labeled `FRAME_NOT_FOUND` or `Estimated (Unverified)`.
