# ASTRA — Illustrative End-to-End Worked Example

> **Disclaimer:** This walkthrough is an **illustrative, mathematically consistent educational example**—not an experimental benchmark claim.

**Illustrative Input:** Recorded `.iq` (`complex64`), Duration = `1.0 s`, Sample Rate $f_s = 1{,}000{,}000\text{ Hz}$ ($N = 1{,}000{,}000$ samples), True Modulation = `QPSK`, Symbol Rate $R_s = 10{,}000\text{ Bd}$ ($\text{SPS} = f_s / R_s = 100$), $\text{SNR} = 15\text{ dB}$, $\text{CFO} = +500\text{ Hz}$, Payload = `"HELLO"` (`0x48 45 4C 4C 4F`, CRC-16 appended).

1. **Stage 0 (Burst Detection):** EMA power across $10^6$ samples detects burst from sample `120,000` to `220,000` (`100 ms` active burst, `1,000` symbols).
2. **Stage 1 (Conditioning):** DC mean subtracted; RMS divided so $\frac{1}{N_{\text{burst}}}\sum |z_{\text{norm}}[n]|^2 = 1.0$.
3. **Stage 2 (Spectral & Channel):** Welch PSD ($N_{\text{fft}}=1024$) shows 95% OBW $\approx (1 + 0.35) \times 10\text{ kHz} = 13.5\text{ kHz}$, centered at $+500\text{ Hz}$. Noise floor outside OBW yields $\widehat{\text{SNR}} \approx 15.0\text{ dB}$.
4. **Stage 3 (Modulation AI):** 3 burst windows (`[2, 2048]`) + STFT (`[1, 128, 128]`) + cumulants ($C_{40} \ne 0, C_{42} \approx -1$) fuse to `QPSK` (`p = 0.94`).
5. **Stage 4 (Symbol Rate):** Decimated cyclostationary $|z|^2$ spectrum peaks at $10{,}000\text{ Hz}$; XGBoost ranker scores `10,000 Bd` #1 (`0.91`).
6. **Stage 5 & Path A (`<= 10s`):** Candidate `(QPSK, 10000 Bd)` ($\text{SPS}=100 \ge 1.4$) emitted as `TRIAGE_READY` (`~1.1s` elapsed).
7. **Stage 6 (Sync):** Multiply by $e^{-j 2\pi (500) n / 10^6}$, RRC match-filter ($\beta=0.35$), Gardner TED decimates `100:1` to `1,000` symbols, 4th-power Costas locks phase ($\text{EVM} \approx 17.8\%$ at 15 dB SNR).
8. **Stage 7 (Demod):** Gray QPSK maps each symbol to 2 soft LLRs (`2,000` bits) + $90^\circ/180^\circ/270^\circ$ variants.
9. **Stages 8–10 (Deinterleave, FEC, Validation):** Identity/Block deinterleaver + uncoded/Viterbi -> CRC-16 check passes (`crc_passed = True`) on the `0°` variant -> early stop!
10. **Stages 11–14 (Rank, Transformer, Payload, Report):** `PipelineScoringEngine` selects winning path -> `BitstreamStructureModel` segments `[SYNC | HEADER | PAYLOAD ("HELLO") | CRC]` -> `ExplainabilityEngine` logs why `8PSK` failed CRC -> persisted as `VALIDATED` -> exported to HTML/PDF + SigMF.

**Other Families:** For `2-FSK`/`4-FSK`, Stage 6 replaces Costas PLL with instantaneous frequency discriminator $\arg(z[n]z^*[n-1])$; for `4-ASK`/`OOK`, Stage 6 uses envelope AGC + real-axis slicer.
