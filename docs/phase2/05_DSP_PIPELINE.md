# ASTRA — Complete Signal Processing Pipeline Design

This document maps all **42 DSP/recovery responsibilities** onto the **14 canonical pipeline stages** with exact mathematical formulations, worked numerical parameters, complexity, and failure modes.

---

## 1. Mathematical & Algorithmic Specification by Layer

### Layer 1: Acquisition, Buffering & Burst Detection (Stage 0)
- **01–03. Acquisition, Format & Metadata**: Reads interleaved/planar `.iq`, `.npy`, `.wav` (mono converted via analytic Hilbert $x_a[n] = x[n] + j\mathcal{H}\{x[n]\}$), `.sigmf-data/.sigmf-meta`, or live RTL-SDR uint8 IQ normalized via $z[n] = \frac{(I[n] - 127.5) + j(Q[n] - 127.5)}{127.5}$.
- **04–07. Ring Buffer, Burst Detection & Segmentation**:
  - Instantaneous power $P[n] = |z[n]|^2$, smoothed with exponential moving average $\bar{P}[n] = \alpha P[n] + (1-\alpha)\bar{P}[n-1]$ ($\alpha = 0.05$).
  - Noise floor $\hat{N}_0 = \text{median}(\bar{P}) / \ln 2$ (robust against burst duty cycle).
  - Burst trigger when $\bar{P}[n] > \gamma \hat{N}_0$ ($\gamma = 10^{6/10} \approx 3.98$, i.e., +6 dB above noise floor) with hangover padding $\pm 256$ samples.
  - **Complexity:** $\mathcal{O}(N)$ per block ($<2\text{ ms}$ for $10^6$ samples in vectorized NumPy).
  - **Failure Mode:** Continuous-wave or >50% duty-cycle signals inflate median noise floor; fallback uses lower 20th-percentile quantile $Q_{0.20}(\bar{P})$.

### Layer 2: Conditioning, Spectral Estimation & Triage (Stages 1–5)
- **08–09. DC Offset & RMS Normalization (Stage 1)**:
  $$z_c[n] = z[n] - \frac{1}{N}\sum_{k=0}^{N-1} z[k], \qquad z_{\text{norm}}[n] = \frac{z_c[n]}{\sqrt{\frac{1}{N}\sum_{k=0}^{N-1}|z_c[k]|^2 + \epsilon}}$$
  *(Worked example for $N=10^6$, $P_{\text{raw}}=0.04$: $\text{RMS}=0.2$, $z_{\text{norm}}$ has unit power $1.0$.)*
- **10–11. Filtering & Resampling**: Optional channelizer low-pass FIR + rational polyphase resampling (`scipy.signal.resample_poly`) when oversampling $\text{SPS} > 16$ to cap CPU cost in symbol-rate search.
- **12–17. FFT, Welch PSD, Spectrogram, OBW, Noise Floor & SNR (Stage 2)**:
  - Welch PSD $S_{xx}(f_k)$ using Hann window ($N_{\text{fft}}=1024$, 50% overlap).
  - **95% Occupied Bandwidth (OBW)**: Smallest $[f_L, f_H]$ such that $\sum_{f_k \in [f_L, f_H]} S_{xx}(f_k) \ge 0.95 \sum_k S_{xx}(f_k)$.
  - **SNR Estimation**: $\widehat{\text{SNR}}_{\text{dB}} = 10 \log_{10}\left(\frac{\max(0, P_{\text{in-band}} - \hat{N}_0 \cdot B_{\text{occ}})}{\hat{N}_0 \cdot B_{\text{occ}} + \epsilon}\right)$, where $\hat{N}_0$ is the 20th-percentile PSD bin outside OBW.
  - **Complexity:** $\mathcal{O}(N \log N_{\text{fft}})$ ($\approx 15\text{ ms}$ for $10^6$ samples).
- **18. Coarse Carrier Frequency Offset (Stage 2 / Rapid Triage)**:
  - Spectral centroid $\Delta f_{\text{coarse}} = \frac{\sum_k f_k S_{xx}(f_k)}{\sum_k S_{xx}(f_k)}$ for symmetric modulations, refined via $M$-th power FFT peak $\arg\max_f |\text{FFT}(z_{\text{norm}}^M)| / M$ ($M \in \{2, 4\}$).
- **19–21. Feature Extraction, AI Classification & Fusion (Stage 3)**:
  - 1D window `[2, 2048]`, 2D STFT spectrogram `[1, 128, 128]` (`n_fft=128, hop=32`), 4th/6th-order cumulants ($C_{40}, C_{42}, C_{63}$), and 36-feature RF support.
- **22. Symbol-Rate Estimation (Stage 4)**:
  - Cyclostationary square-law/envelope spectrum $|\text{FFT}(|z|^2)|$ + instantaneous frequency $\phi'[n] = \arg(z[n]z^*[n-1])$ + 20-feature XGBoost ranker (`checkpoints/symbol_rate_ranker.joblib`).
  - **Proposed Improvement:** Downsample/decimate wide-bandwidth captures before `extract_instantaneous_frequency_candidates` and vectorize `parabolic_peak_refinement` to cut CPU time from ~580 ms to `<50 ms`.
- **23–25. Candidate Generation & Rapid Triage (Stage 5)**:
  - Synthesizes Top-K `(mod, baud)` hypotheses with $\text{SPS} = f_s / R_s \ge 1.4$ and emits **Path A Rapid Triage** (`<= 10s`).

### Layer 3: Physical Synchronization & Demodulation (Stages 6–7)
- **26–28. Frequency, Timing & Phase Recovery (Stage 6)**:
  - Coarse FLL/FFT CFO removal $\tilde{z}[n] = z[n] e^{-j 2\pi \widehat{\Delta f} n / f_s}$.
  - RRC matched filtering ($\beta = 0.35$).
  - Gardner Timing Error Detector: $e_\tau[k] = \text{Re}\{ (y[k] - y[k-1]) y^*[k - \tfrac{1}{2}] \}$.
  - Costas / Decision-Directed PLL: $e_\theta[k] = \text{Im}\{ y[k] \hat{a}_k^* \}$, 2nd-order loop filter.
  - Fallback: `AdaptiveSyncDemodOptimizer` (4-phase × 3-scale reward search) once per failed dense PSK/QAM candidate.
  - **Proposed Improvement:** Dedicated envelope AGC for `4-ASK`, `8-ASK`, `OOK` and half-symbol Q-delay recovery for `OQPSK`.
- **29–31. Demodulation, Hard Bits & Soft LLRs (Stage 7)**:
  - Max-log-MAP LLR per bit $b_i$:
    $$\text{LLR}(b_i) \approx \frac{1}{\sigma^2} \left( \min_{s \in \mathcal{S}_i^{(0)}} |y_k - s|^2 - \min_{s \in \mathcal{S}_i^{(1)}} |y_k - s|^2 \right)$$
  - Generates $90^\circ / 180^\circ / 270^\circ$ phase-ambiguity variants for blind rotational invariance.

### Layer 4: Deinterleaving, FEC & Validation (Stages 8–10)
- **32. Deinterleaving (Stage 8)**: Blind search over Block $(R \times C)$, Convolutional, Diagonal, and PRBS permutations scored by byte/autocorrelation structure.
- **33. FEC Decoding (Stage 9)**: Soft-input Viterbi ($K=7$, vectorized branch metric precomputation), Reed-Solomon, Concatenated RS+Viterbi, LDPC, and uncoded pass-through.
- **34–35. Frame Detection & CRC Validation (Stage 10)**: Sync-word correlation + table-cached CRC-8/16/CCITT/32 (`_CRC_TABLE_CACHE`) + syndrome/re-encoding checks.

### Layer 5: Ranking, Bitstream Intelligence, Payload & Reporting (Stages 11–14)
- **36–42. Ranking, Bitstream Transformer, Payload, Explainability, Storage & Reporting**:
  - 105-feature XGBoost `PipelineScoringEngine` ranks complete trajectories.
  - `BitstreamIntelligenceEngine` (entropy, FFT frame period) + `BitstreamStructureModel` (per-bit `SYNC`/`HEADER`/`PAYLOAD`/`CRC`).
  - `HeaderPayloadExplorer.explore()` + `ExplainabilityEngine.explain()` -> SQLite DB -> Desktop / 360px Mobile / Jinja2-ReportLab PDF / SigMF.
