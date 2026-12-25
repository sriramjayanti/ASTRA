# ASTRA — Code & Model Audit (`HWA26-WM33`)

Back to [`README.md`](../../README.md) · Models: [`../ai_ml/DL_AND_NN_ARCHITECTURES.md`](../ai_ml/DL_AND_NN_ARCHITECTURES.md)

- **Audited revision:** `master` at `6abe55be5f1b81a32326f4591a0b160ff5cfd0db` (`phase2-final`).
- **Registered models (`models/model_manifest.json`):** `7/7` present (`ResNet1DV2`, `SpectrogramCNN2DV2`, `fusion`, `symbol_rate_ranker`, `pipeline_scorer_xgb`, `bitstream_transformer`, `random_forest_support`).
- **Runtime pipeline imports (`validate_installation.py`):** `11/11` OK.
- **Known disconnected/bypassed items:** `LearnedFusionMLP` (`43.33%` val, bypassed by `weighted_probability`), `pipeline_scorer_xgb` (offline artifact), `random_forest_support` (missing `ASK`/`32QAM` mapping).
