# ASTRA — Visualization & Graph Architecture

**Rule:** Never generate production graphs from fabricated data; downsample large arrays (`<= 2048` points) for fast rendering; clearly label mandatory vs. optional Phase-2 plots.

| Visualization | Phase-2 Priority | X-Axis (Units) | Y-Axis (Units) | Calculation / Source | Library (Desktop / Web & Report) | Success vs. Unsuccessful Visual Cue |
|---|---|---|---|---|---|---|
| **Raw IQ & Amplitude vs Time** | Mandatory (R1/R3) | Time (`ms`) | Amplitude (`norm`) | `Re(z), Im(z), |z|` | PyQtGraph / Canvas / Matplotlib | Clear burst envelope vs. flat noise |
| **FFT / Welch PSD & Noise Floor** | Mandatory (R3) | Freq offset (`kHz`) | Power (`dBFS/Hz`) | `scipy.signal.welch` + 20th-pct floor | PyQtGraph / Matplotlib | Distinct flat-top/hump signal >6 dB above floor |
| **Spectrogram / Waterfall** | Mandatory (R3) | Time (`ms`) or Freq (`kHz`) | Freq (`kHz`) or Time (`ms`) | STFT magnitude `20 log10(|S|)` | PyQtGraph / Matplotlib | Sharp FSK tones or band-limited burst |
| **Burst Detection Timeline** | Mandatory (R1) | Time (`ms`) | Power (`dBFS`) + Mask | EMA power vs. threshold `N0 + 6 dB` | PyQtGraph / Canvas | Highlighted green burst spans |
| **Constellation Diagram** | Mandatory (R3) | In-Phase `I` | Quadrature `Q` | Post-sync `symbol_samples` | PyQtGraph / Matplotlib | Tight discrete clusters vs. smeared ring/cloud |
| **Modulation Confidence Chart** | Mandatory (R1/R3) | Probability (`0..1`) | Class Name | Fused Top-K probabilities | PyQtGraph / Matplotlib | Top-1 >= 0.70 with wide margin |
| **Symbol-Rate Candidate Chart** | Mandatory (R3) | Baud (`kBd`) | Ranker Score | `SymbolRateEstimator` Top-K | PyQtGraph / Matplotlib | Single dominant peak at true baud |
| **Candidate Ranking & Rejection** | Mandatory (R3) | Score (`0..1`) | Candidate Path | `PipelineScoringEngine` + `rejection_reason` | Table + Bar / Jinja2 | Top candidate green (`CRC PASS`) |
| **Bitstream & Frame Structure** | Mandatory (R3) | Bit Index | Region Class (`SYNC/HDR/PAY/CRC`) | `BitstreamStructureModel` | Color-coded strip / Jinja2 | Contiguous `SYNC -> HEADER -> PAYLOAD -> CRC` |
| **Accuracy vs. SNR Curve** | Mandatory (R2) | SNR (`dB`, `0..20`) | Accuracy (`%`) | Blind evaluator per SNR bin | Matplotlib / Plotly | `>= 90%` at `SNR >= 10 dB` threshold line |
| **CRC Pass & Top-1 vs Top-K Curve** | Mandatory (R2) | SNR (`dB`) or Mod | CRC Pass (`%`) | Blind Top-1 vs Top-K runs | Matplotlib / Plotly | `>= 80%` at `SNR >= 12 dB`; Top-K above Top-1 |
| **Confusion Matrix** | Optional (R2) | Predicted Class | True Class | Post-hoc evaluator matrix | Matplotlib | Strong diagonal |
| **Eye Diagram & Phase vs Time** | Optional | Symbol Phase (`UI`) | Amplitude | Zero-crossing aligned IQ | PyQtGraph | Open eye vs. closed eye |
