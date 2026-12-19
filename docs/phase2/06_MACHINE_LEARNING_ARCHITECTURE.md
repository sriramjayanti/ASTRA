# ASTRA — Machine Learning Architecture & Model Registry

**Principle:** Reuse existing verified models wherever possible; diagnose preprocessing/integration mismatches before proposing retraining; never hardcode model dimensions or confuse registered classes with trained classes.

---

## 1. Authoritative Model Registry (Verified on Disk)

| Model ID | File Path | Architecture | Input Shape / Features | Output / Classes | Verified SHA-256 (Manifest) |
|---|---|---|---|---|---|
| `astra_resnet1d_v2` | `checkpoints/astra_resnet1d_v2.pt` | `ResNet1DV2` (PyTorch) | `[B, 2, 2048]` (DC-removed unit-RMS I/Q) | 16 logits + 256-dim embedding | `74201f97b86d704e92d0c266223205d223256db7b5fcc50021d2f02c67548f49` |
| `astra_spectrogram_cnn_v2` | `checkpoints/astra_spectrogram_cnn_v2.pt` | `SpectrogramCNN2DV2` (PyTorch) | `[B, 1, 128, 128]` (STFT Hann `n_fft=128, hop=32`) | 16 logits + 256-dim embedding | `754d59b12a73f0ac8cd441cbff5a571919d5306ecde4472890b31a2a079ef9b3` |
| `astra_learned_fusion` | `checkpoints/astra_learned_fusion.pt` | `LearnedFusionMLP` (`544 -> 256 -> 128 -> 16`) | `[feat_1d(256), feat_2d(256), logits_1d(16), logits_2d(16)]` | 16 fused logits | *(Unregistered in `model_manifest.json` — must add)* |
| `random_forest_support` | `checkpoints/random_forest_support.joblib` | `RandomForestSupportEngine` (sklearn) | 36 spectral/cumulant/envelope features | Broad family (`FSK/PSK/QAM/ASK/UNKNOWN`) + 4 quality flags | *(Not in `model_manifest.json`)* |
| `symbol_rate_ranker` | `checkpoints/symbol_rate_ranker.joblib` | `XGBoostSymbolRateRanker` | 20 cyclostationary/IF candidate features | Candidate baud probability | `7bc5d001b76a9a53cf1e8f1a2e1af782d070dc3bc8ac07529b49f0212be51611` |
| `pipeline_scorer_xgb` | `checkpoints/pipeline_scorer_xgb/xgboost_model.json` + `calibrator.joblib` | `XGBoostPipelineScorer` | 105 cross-stage trajectory features | Calibrated candidate path probability | *(Calibrated XGBoost)* |
| `bitstream_transformer` | `checkpoints/bitstream_transformer/best_model.pth` | `ASTRABitstreamCNNTransformer` | `[B, L]` bit sequence + padding mask | Per-bit `SYNC/HEADER/PAYLOAD/CRC` + boundary logits | *(Unregistered in `model_manifest.json` — Macro-F1 `0.7965`)* |

---

## 2. Root-Cause Diagnosis of Current Blind Classification Performance

Measured Phase-1 true blind baseline (`checkpoints/true_blind_benchmark_results.json`, `52e76dc`):
- `full_verification_suite` (70 captures): **17.14% Top-1**, **71.43% Top-K**
- `ASTRA_FINAL_TEST_SET` (1,000 signals + 50 noise): **33.7% Top-1**, **81.2% Top-K**, **74.0% Noise FPR**

**Why Top-K is 71%–81% while Top-1 is 17%–34% (before jumping to blind retraining):**
1. **Training Volume & Distribution Mismatch:** V3 checkpoints were trained on `ASTRA_MODULATION_V3_AUGMENTED` with only **150 captures/class** (2,400 total), causing confusion among higher-order PSK/QAM (`16QAM`/`32QAM`/`64QAM`) and ASK/PSK at low/moderate SNR.
2. **Single-Window Inference (`iq_proc[:2048]`):** `run_full_pipeline()` passes only the first 2,048 samples (`10.6 ms` at 192 kS/s, `2.0 ms` at 1 MS/s) to `ASTRAFusionEngine`—if the burst starts after sample 2,048 or contains preamble/noise at index 0, the classifier sees noise!
3. **Un-calibrated Temperature & `UNKNOWN` Thresholding:** `fusion_config.yaml` sets `calibration.enabled: false`, and `UNKNOWN` is treated as a 16th softmax logit rather than an OOD energy/entropy/confidence gate—explaining the **74.0% Noise FPR**.
4. **Class Aliasing Conflict:** `OQPSK` aliases to `MSK` (`class_schema.py`), misrouting `OQPSK` to FSK instead of linear PSK.

---

## 3. Phase 2 ML Strategy (Reuse First, Targeted Calibration/Training Second)

1. **Multi-Window Burst-Aligned Inference (Zero Retraining):** Run `ASTRAFusionEngine` on **detected burst windows** (3–5 windows averaged in log-probability space) rather than blind `iq_proc[:2048]`.
2. **OOD / Noise Rejection Gate:** Combine `RandomForestSupportEngine.predict_family()` `UNKNOWN` probability + spectral flatness + normalized fusion Shannon entropy ($H(p)/\ln 16 > \tau_{\text{OOD}}$) before emitting a known modulation.
3. **Targeted Retraining Only Where Needed for R2 (`>=90%` @ SNR `>=10 dB`):**
   - Generate controlled 16-class synthetic dataset (`>=1,000` captures/class across 0–20 dB SNR, split strictly by `source_id`) -> fine-tune/retrain `ResNet1DV2`, `SpectrogramCNN2DV2`, `LearnedFusionMLP` (with temperature scaling enabled), and `symbol_rate_ranker` so Top-1 modulation reaches `>=90%` at `SNR >= 10 dB`.
4. **Integrity Verification:** Update `models/model_manifest.json` with SHA-256 hashes for all 7 active checkpoints and verify hashes at backend startup.
