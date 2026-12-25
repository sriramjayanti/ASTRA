# ASTRA — Classical ML Overview (`HWA26-WM33`)

Back to [`README.md`](../../README.md) · Deep learning: [`DL_AND_NN_ARCHITECTURES.md`](DL_AND_NN_ARCHITECTURES.md)

| Model | Checkpoint | Runtime Status | Details |
|---|---|---|---|
| **`XGBoostSymbolRateRanker`** | `checkpoints/symbol_rate_ranker.joblib` / `symbol_rate_xgb.json` | **Operational** | Ranks cyclostationary & transition-rate baud candidates; trained on hybrid CSPB.ML.2018R2 + synthetic FSK/continuous bauds |
| **`RandomForestSupportEngine`** | `checkpoints/random_forest_support.joblib` | **Offline / partial** | 38 features, `900` train / `300` val; `family_model` accuracy `96.67%` (`FSK`/`PSK`/`QAM`/`UNKNOWN` only; missing `ASK`/`32QAM`), `quality_model` (`low_snr` `100%`, `multipath` `84.0%`, `cfo_affected` `79.3%`, `clipped` `62.0%`) |
| **`PipelineScorer` (XGBoost)** | `checkpoints/pipeline_scorer_xgb/xgboost_model.json` + `calibrator.joblib` | **Offline artifact** | 105-feature schema (`astra_pipeline_xgb_v1`), `42,000` train / `9,000` val, `best_iteration: 189`; not wired into primary CLI heuristic ranker |
