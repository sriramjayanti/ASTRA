# ASTRA — Independent Blind Benchmark Plan (R2)

**Zero-Oracle Rule:** Ground truth (`modulation`, `symbol_rate_hz`, `cfo_hz`, `snr_db`, `fec`, `interleaver`, `payload_bits`) is strictly isolated in the Generator and Evaluator—never passed to the Inference Engine and never encoded in capture filenames passed to inference.

---

## 1. Benchmark Matrix & Dynamic Eligibility

- **Modulation Selection:** Dynamically queried from `ModulationRegistry.list_eligible(min_level=6)` -> **10 eligible modulations** currently (`2-FSK, 4-FSK, BPSK, QPSK, 8PSK, DQPSK, MSK, 16QAM, 64QAM, 256QAM`), exceeding the official minimum of **8+ modulations** without hardcoding.
- **SNR Grid:** `6` fixed levels: **`0, 5, 10, 12, 15, 20 dB`**.
- **Captures per `(Modulation, SNR)` Cell:** `5` captures -> `10 × 6 × 5 = 300` signal captures + `30` negative/OOD noise captures = **330 total captures** (exceeds `>= 300` official minimum), generated with fixed `seed = 20261218`.
- **Impairments:** Randomized per capture from seeded RNG: symbol rate (`12–32 kBd`), CFO (`±5%` of baud), phase offset (`[0, 2π)`), fractional timing offset (`[-0.5, +0.5]` sym), Block/Convolutional/Identity interleaving, Viterbi/Uncoded FEC, CRC-16 framed payloads.

---

## 2. Three-Component Isolation

1. **`phase2/benchmark/generator.py`**: Produces anonymous `cap_0001.iq`..`cap_0330.iq` + isolated `ground_truth_manifest.json` (with `dataset_sha256` & `seed`).
2. **`phase2/benchmark/runner.py`**: Feeds ONLY `(iq_array, sample_rate_hz)` into the shared pipeline in both **`top_k=1`** and **`top_k=3`** modes on the identical capture set; saves `raw_predictions.json`.
3. **`phase2/benchmark/evaluator.py`**: Joins `raw_predictions.json` with `ground_truth_manifest.json` post-hoc.

---

## 3. Formal Metric Definitions & R2 Targets

| Metric | Formula / Condition | R2 Acceptance Target |
|---|---|---|
| **Modulation Top-1 Accuracy** | $\frac{1}{N_{\text{sig}}} \sum \mathbb{I}(\hat{m}_1 = m_{\text{gt}})$ | **`>= 90%` at `SNR >= 10 dB`** |
| **Modulation Top-K Retention** | $\frac{1}{N_{\text{sig}}} \sum \mathbb{I}(m_{\text{gt}} \in \hat{M}_{1..K})$ | Tracked per SNR |
| **Symbol-Rate Top-1 (±5%)** | $\frac{1}{N_{\text{sig}}} \sum \mathbb{I}(|\hat{R}_s - R_{\text{gt}}| / R_{\text{gt}} \le 0.05)$ | Tracked per SNR |
| **CRC Pass Rate** | $\frac{1}{N_{m, \text{SNR}}} \sum \mathbb{I}(\text{crc\_passed} \land \text{payload\_match})$ | **`>= 80%` per modulation at `SNR >= 12 dB`** |
| **Top-K Beam Gain** | $\Delta_{\text{CRC}} = \text{CRC}_{\text{Top-K}} - \text{CRC}_{\text{Top-1}}$ | Positive improvement reported |
| **Noise / OOD FPR** | $\frac{1}{N_{\text{noise}}} \sum \mathbb{I}(\hat{m}_1 \ne \text{UNKNOWN})$ | `< 5%` |
| **Provenance Record** | Saved alongside results: `dataset_hash`, `seed`, `model_hashes`, `git_commit`, `cpu/gpu_info`, `timestamp` | Mandatory |
