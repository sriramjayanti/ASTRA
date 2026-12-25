# ASTRA — Signal Routing & Candidate Beam (`HWA26-WM33`)

Back to [`README.md`](../../README.md) · Pipeline: [`../PIPELINE_FLOW.md`](../PIPELINE_FLOW.md)

1. **Format routing:** File extension selects loader (`.wav` via WAV header, `.sigmf-data` via `.sigmf-meta`, `.iq`/`.bin`/`.npy` via companion `.json` sidecar). Missing sample-rate metadata is rejected without guessing.
2. **Modulation candidate selection:** Fusion Top-4 probabilities restricted to the deployment's trained/eligible signal classes (`checkpoint trained classes ∩ registry L5`).
3. **Baud candidate selection:** `SymbolRateEstimator` XGBoost-ranked estimates plus transition-rate candidates at ranks 4 and 6, deduplicated within `0.5%`, capped at Top-24.
4. **Beam ordering & limit:** All `(mod, baud)` pairs ordered by `priority = baud_rank + 2 * (mod_rank - 1)`, truncated to **`K=48`**.
   - **Top-1 mode** evaluates candidate `#1` only.
   - **Top-K mode** evaluates up to `48` candidates and promotes the first CRC-16-CCITT valid winner.
5. **Fallback routing:** If no CRC-valid frame is found on an R1 burst, `phase2/reporting/r2_fallback.py::recover_with_r2()` retries with the R2 beam. If still unverified and CNN-Transformer `frame_regions` exist, R3 renders **`Estimated (Unverified)`**.
