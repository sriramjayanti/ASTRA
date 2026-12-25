# ASTRA — Low-Level Design (`HWA26-WM33`)

Back to [`README.md`](../../README.md) · HLD: [`HLD.md`](HLD.md)

## Key Interfaces & Tensor Contracts
- **`ResNet1DV2` (`astra_modulation_v2/models/resnet1d.py`):** Input `(B, 2, 2048)` float32 (I/Q channels) → 256-dim embedding → `16` logits.
- **`SpectrogramCNN2DV2` (`astra_modulation_v2/models/spectrogram_cnn.py`):** Input STFT spectrogram (`n_fft=128`, `hop_length=32`, `win_length=128`, Hann, `fftshift=true`) → 256-dim embedding → `16` logits.
- **`ASTRAFusionEngine` (`astra_fusion/src/inference.py`):** Mode `weighted_probability`, weights `0.65` (1D) / `0.35` (2D), temperature `1.5` each.
- **`ASTRABitstreamCNNTransformer` (`astra_bitstream_transformer/src/models.py`):** Input `(B, 6, 2048)` → per-bit logits (`6` classes) + boundary/frame head.
- **`ChunkReplayWorker` / `BurstTriageWorker` (`astra_gui/src/widgets/r1_triage_tab.py`):** `QThread` workers communicating via `queue.Queue(maxsize=128)` and Qt signals (`chunk_ready`, `burst_triaged`).
- **FastAPI Routes (`phase2/api/server.py`):** `GET /health`, `POST /auth/login`, `POST /api/analyze`, `POST /api/report/export`, `POST /api/batch`, `GET /api/audit-logs`, `POST /api/admin/users`, `GET /api/admin/users`, `POST /api/admin/users/{username}/active`.
