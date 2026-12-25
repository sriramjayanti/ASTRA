# ASTRA — Future Work & Roadmap (`HWA26-WM33`)

Back to [`README.md`](README.md) · Current limitations: [`KNOWN_LIMITATIONS.md`](KNOWN_LIMITATIONS.md)

The items below are **proposed future enhancements**, not currently implemented features:

1. **Real protocol link-layer decoders:** Add RTTY (ITA2/Baudot), PSK31 (Varicode), AX.25 (NRZI + bit-unstuffing + CRC-16-X.25), ADS-B (PPM + CRC-24), and FT8 (Costas + LDPC(174,91) + CRC-14) to `astra_payload_explorer/configs/protocol_profiles.yaml`.
2. **Local SDR drivers:** Integrate direct `pyrtlsdr` / `SoapySDR` hardware capture backends alongside KiwiSDR.
3. **Full 16-class retraining & RF support update:** Fine-tune `16PSK`, `DQPSK`, `32QAM`, `64QAM`, `256QAM`, and `8-ASK` on real+synthetic data, and add `ASK`/`32QAM` mappings to `astra_random_forest/src/label_mapping.py`.
4. **Active `PipelineScorer` & calibrated fusion:** Wire `checkpoints/pipeline_scorer_xgb/` into the primary candidate ranker after out-of-fold validation and retrain `LearnedFusionMLP` only when it exceeds `weighted_probability` on held-out data.
5. **Expanded real-world OTA validation:** Evaluate against licensed/open captures such as Panoradio HF, RadioPile, and LoRaIQ (as OOD/protocol benchmarks).
6. **Hardware acceleration & batch parallelism:** Run the R2 324-capture benchmark concurrently across CPU cores or batched CUDA inference to cut runtime from ~11 min to under 2 min.
