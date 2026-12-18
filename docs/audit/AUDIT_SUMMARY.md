# ASTRA — Executive Audit Summary
**Audit Date:** 2026-12-17

---

## 1. What Is Already Working
- **End-to-End 14-Stage Pipeline:** `astra_cli/analyze.py` (`run_full_pipeline()`) and `astra_gui/src/app/pipeline_controller.py` both execute the real pipeline end-to-end across Stages 1–14 + Explainability, supporting `.iq`, `.bin`, `.npy`, mono/stereo `.wav` (Hilbert conversion for mono), and `.sigmf-data/.sigmf-meta`.
- **All Active Models & Engines Wired:** `ResNet1DV2`, `SpectrogramCNN2DV2`, `LearnedFusionMLP` (`checkpoints/astra_learned_fusion.pt`), `apply_statistical_prior_gating`, `RandomForestSupportEngine` (family + quality), `SymbolRateEstimator` (`symbol_rate_ranker.joblib`), `ConstellationAnalyzer`, `AdaptiveSyncDemodOptimizer` fallback, `PipelineScoringEngine` (`pipeline_scorer_xgb`), `BitstreamIntelligenceEngine`, `BitstreamStructureModel` (`checkpoints/bitstream_transformer/best_model.pth`, Macro-F1 `0.7965`), `HeaderPayloadExplorer.explore()`, and `ExplainabilityEngine`.
- **8-Engine Synthetic Data Factory:** `astra_synthetic/` implements Payload, Framing, FEC, Interleaving, Modulation, Channel, Capture, and Ground-Truth Orchestration with 48 unit tests.
- **Health & Test Baseline:** `scripts/validate_installation.py` passes; `pytest -q` passes **25/25** tests in `26.71s`.

---

## 2. Top Critical Issues Found
1. **Oracle Contamination in Master Benchmark (`scripts/benchmark_end_to_end_astra.py`):** Stages 6–9 in `RESULTS.md` (`99.90%` sync lock, `100.00%` interleaver, `74.10%` FEC) were evaluated using ground-truth `gt_mod`, `gt_baud`, and `gt_mod_bits` fallback—not purely blind candidate beams.
2. **Under-Trained 16-Class Models:** `ASTRA_MODULATION_V3_AUGMENTED` has only **150 captures/class** (2,400 total), yielding `41.00%` Top-1 in `v3_evaluation_report.json` and `43.33%` OOF val accuracy in `LearnedFusionMLP`.
3. **Missing External Datasets:** Raw 28 batches of `CSPB.ML.2018R2` are not on disk (only extracted `cspb_*.iq` subsets in `ASTRA_MODULATION_DATASET_V2`), and `torchsig` is not installed.
4. **Taxonomy Aliasing Edge Case:** `OQPSK` is aliased to `MSK` (FSK pipeline) instead of linear PSK in `class_schema.py` / `classes.py`.
5. **Unregistered Checkpoints in Manifest:** `models/model_manifest.json` does not yet list the newly trained `checkpoints/astra_learned_fusion.pt` and `checkpoints/bitstream_transformer/best_model.pth`.

---

## 3. Recommended Next Action
**Execute Phase 1 (`scripts/run_true_blind_benchmark.py`) first**, so you have an uncontaminated, 100% blind end-to-end baseline across all 16 classes before generating the 24k–32k full-chain synthetic dataset (Phase 2) and retraining the 16-class models (Phase 3).
