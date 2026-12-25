# ASTRA — End-to-End Pipeline Flow (`HWA26-WM33`)

Back to [`README.md`](../README.md) · Architecture: [`ARCHITECTURE.md`](../ARCHITECTURE.md)

| Logical Step | Input | Operation / Algorithm | Output | Primary Module |
|---|---|---|---|---|
| 1. Acquisition | `.iq`/`.wav`/`.npy`/`.sigmf`/KiwiSDR | Format parsing & metadata validation | `complex64` IQ + `Fs` | `astra_cli/analyze.py`, `phase2/sources/` |
| 2. Streaming & Gate | 4,096-sample chunks | Energy detector (`+8 dB`, hold 2 chunks) | Queued bursts (`queue.Queue`) | `astra_gui/src/widgets/r1_triage_tab.py` |
| 3. DSP Preprocessing | Raw burst IQ | DC removal, RMS norm, FFT/STFT/Welch PSD | Clean IQ + SNR/CFO/BW | `astra_symbol_rate/src/preprocessing.py` |
| 4. AI Modulation | `2×2048` IQ + `STFT(128,32)` | `ResNet1DV2` (`0.65`) + `SpectrogramCNN2DV2` (`0.35`) | Ranked Top-K mod probs | `astra_fusion/src/inference.py` |
| 5. Symbol-Rate Rank | Clean IQ | Cyclostationary peaks + `XGBoostSymbolRateRanker` | Top-K baud rates | `astra_symbol_rate/` |
| 6. Candidate Beam | Mod Top-4 × Baud Top-K | Priority sort `baud_rank + 2*(mod_rank-1)`, cap `K=48` | Bounded candidate list | `phase2/mentor_demo/r2_benchmark.py` |
| 7. Sync & Demod | IQ + `(mod, baud)` | CFO correction, timing, phase, hard/soft LLR | Symbols, bits, LLRs, EVM | `astra_synchronization/`, `astra_demodulation/` |
| 8. Deinterleave & FEC | Bits / LLRs | Permutation inverse; Viterbi / RS / LDPC | Decoded bitstream | `astra_interleaver/`, `astra_fec/` |
| 9. Frame & CRC-16 | Decoded bits | Sync search (`0x1ACFFC1D` / `0xEB90`) + CRC-16-CCITT | `CRC_PASS` or `FRAME_NOT_FOUND` | `astra_validation/src/crc.py` |
| 10. Fallback Structure | Unverified bits | `ASTRABitstreamCNNTransformer` region tagging | `Estimated (Unverified)` | `astra_bitstream_transformer/` |
| 11. Report & Export | Winner + traces | HTML, ReportLab PDF, Batch-50 CSV/JSON, SigMF v1.2 | Saved evidence artifacts | `phase2/reporting/` |
