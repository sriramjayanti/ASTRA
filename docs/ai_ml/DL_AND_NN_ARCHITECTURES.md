# ASTRA — Deep Learning & Neural Network Architectures (`HWA26-WM33`)

Back to [`README.md`](../../README.md) · Classical ML: [`ML_OVERVIEW.md`](ML_OVERVIEW.md)

| Model | Checkpoint (SHA-256 prefix) | Size | Output Head | Active? | Recorded Metric |
|---|---|---:|---:|---|---|
| **`ResNet1DV2`** | `checkpoints/astra_resnet1d_v2.pt` (`449234156e5271f5`) | `4.04 MB` | `16` classes | **Yes (`0.65`)** | `85.19%` val Top-1 (`CSPB.ML.2018R2 + Locked10`) |
| **`SpectrogramCNN2DV2`** | `checkpoints/astra_spectrogram_cnn_v2.pt` (`510565ba69df104e`) | `11.62 MB` | `16` classes | **Yes (`0.35`)** | `79.05%` val Top-1 (`CSPB.ML.2018R2 + Locked10`) |
| **`LearnedFusionMLP`** | `checkpoints/astra_learned_fusion.pt` (`a02711ae91404603`) | `0.71 MB` | `16` classes | **No (bypassed)** | `43.33%` val accuracy (`1,536` train / `384` val windows) |
| **`ASTRABitstreamCNNTransformer`** | `checkpoints/bitstream_transformer/best_model.pt` (`e1273e21f44e5beb`) | `30.11 MB` | `6` token classes | **Yes (fallback)** | Preferred over older `.pth` (`92.03%` val acc / `0.7965` F1) |

**Active Fusion Policy (`astra_fusion/configs/fusion_config.yaml`):** `mode: weighted_probability`, `weight_1d: 0.65`, `weight_2d: 0.35`, `temperature_1d: 1.5`, `temperature_2d: 1.5`.
