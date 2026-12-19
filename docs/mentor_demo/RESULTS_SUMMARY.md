# ASTRA Phase 2 — Mentor Connect 02 Results Summary

**Generated from artefacts:** R1 run `r1_20261219T124917Z` (`2026-12-19T12:49:17Z`) and
R2 official run `r2-official-20261219-151329-379f45` (`2026-12-19T15:13:29Z`).
**Authoritative table:** [`outputs/mentor_demo/requirements.json`](../../outputs/mentor_demo/requirements.json)
· **Markdown mirror:** [`REQUIREMENTS_VERIFICATION.md`](REQUIREMENTS_VERIFICATION.md)
· **Evidence index:** [`README.md`](README.md)

| ID | Official requirement (short) | Target | Actual measured result | Status |
|---|---|---|---|---|
| **R1.1** | SDR or declared recorded OTA feeds ASTRA in near real time | Real IQ streamed with provenance/waveform | 3 genuine recorded OTA replays (38.85 s, 0.999–1.000× real-time) + 3 live KiwiSDR transmissions (262,654 IQ samples); SHA-256 and provenance verified; waveform/power shown | **VERIFIED** |
| **R1.2** | Automatic burst detection + queue, no manual cropping | Detector + real queue | 22 bursts auto-detected across 6 streams (A 6, B 2, C 10, L1 2, L2 1, L3 1); 22 queue rows; 0 dropped; ordered DETECTED→QUEUED→ANALYZING→TRIAGE_READY | **VERIFIED** |
| **R1.3** | Modulation, symbol rate, CFO, SNR within 10 s | ≤10 s queue-inclusive | 22/22 triaged; capture-completion→triage avg **1,129.36 ms**, median **975.91 ms**, p95 **2,139.75 ms**, max **2,433.75 ms**; queue wait max 1,592.16 ms | **VERIFIED** |
| **R1.4** | ≥3 distinct real transmissions processed live | 3 real live transmissions | **3 distinct live RF transmissions** at 14.074 / 10.000 / 15.000 MHz from remote public KiwiSDR `kiwisdr.owdjim.gen.nz:8073` (receive-only; not local RTL-SDR) + 3 recorded OTA replays A/B/C | **VERIFIED** |
| **R2.1** | ≥300 impaired synthetic captures, 8+ modulations, 0–20 dB, fixed seed | ≥300; ≥8 mods; 0–20 dB; seed; independent | **324** signal + 18 OOD captures; **9** modulations; SNR {0,5,10,12,15,20} dB; seed 20261219; 324 unique payloads; 0 duplicates; 0 train/eval overlap; GT separate; dataset hash `5298028295001bb2…` | **VERIFIED** |
| **R2.2** | ≥90% modulation accuracy at SNR ≥10 dB + accuracy-vs-SNR curve | ≥90% Fusion Top-1 | Fusion **201/216 = 93.06%**; 1D ResNet **200/216 = 92.59%**; 2D CNN 181/216 = 83.80%; Top-3 216/216 = 100.00%; overall Top-1 83.95%; macro-F1 85.14% | **VERIFIED** |
| **R2.3** | CRC pass per modulation ≥80% at SNR ≥12 dB | ≥80% each modulation | Top-48 beam: **148/162 = 91.36%** overall; **9/9 modulations pass**: BPSK 100%, QPSK 94.44%, 8PSK 83.33%, 2-FSK 94.44%, 4-FSK 88.89%, MSK 83.33%, 16QAM 94.44%, OOK 94.44%, 4-ASK 88.89%; 0 false positives; 0/18 OOD CRC passes | **VERIFIED** |
| **R2.4** | Top-K beam vs Top-1; improvement reported | Controlled comparison, actual CRC | SNR≥12: Top-1 **29/162 = 17.90%** → Top-48 **148/162 = 91.36%** = **+73.46 pp** (relative **+410.39%**); payload exact 17.90%→91.36%; all-SNR 11.11%→65.43% (+54.32 pp); K=48; 324 vs 7,029 candidates evaluated; avg recovery latency 111.88 → 1,505.64 ms/capture; 119 captures rescued; 0 false positives | **VERIFIED** |

**Overall: 8 VERIFIED · 0 PARTIAL · 0 FAILED · 0 NOT TESTED.**

The CRC target is now met for all 9 modulations at SNR≥12 dB. The smallest margins are
8PSK and MSK (15/18 = 83.33%); the 14 remaining failures/frame-not-found captures stay in
the denominator. No failed capture is removed and no payload is substituted. R2.4's
controlled comparison shows a real +73.46 pp gain from the larger candidate beam with no
false-positive regression.

---

## 1. R1 — measured details

- **Sources:** A 433.92 MHz ISM (HDSDR, 192 kSa/s, 6.965 s, 6 bursts), B POCSAG 2-FSK
  (128 kSa/s, 16.364 s, 2 bursts, centre frequency not stated by uploader), C 410.85 MHz
  UHF telemetry (SDRSharp, 43.75 kSa/s, 15.518 s, 10 bursts); live L1 14.074 MHz
  (87,380 IQ samples, 2 bursts), L2 10.000 MHz (87,894, 1 burst), L3 15.000 MHz
  (87,380, 1 burst). Full provenance/SHA-256 in `recordings/ota/manifest.json` and
  `r1_measurements.json`; see [`R1_EVIDENCE.md`](R1_EVIDENCE.md).
- **Queue:** 22 bursts detected, 22 triaged, 0 dropped, max observed queue depth 2;
  no manual cropping. Detector threshold 3.0 dB; min 2048 / max 65536 samples;
  hangover 1 chunk.
- **Latency (ms):**

| Stage | Mean | Median | P95 | Max |
|---|---:|---:|---:|---:|
| Capture completion → triage (queue-inclusive) | 1,129.36 | 975.91 | 2,139.75 | 2,433.75 |
| Arrival → triage | 2,260.22 | 2,099.39 | 2,558.14 | 8,347.71 |
| Queue wait | 232.88 | 0.26 | 1,226.91 | 1,592.16 |
| Detection | 136.14 | 41.76 | 465.76 | 472.43 |
| DSP/investigation | 7.21 | 7.21 | 11.05 | 13.73 |
| Model inference | 752.92 | 780.59 | 946.99 | 1,016.86 |
| Symbol-rate estimation | 434.57 | 461.43 | 580.88 | 679.95 |
| Triage compute | 760.21 | 787.58 | 956.74 | 1,028.05 |
| Evidence pass | 159.04 | 153.88 | 221.45 | 246.00 |

- **Target:** 10,000 ms → **PASS**; 22/22 within target; worst case 2,433.75 ms.
- **Per-model evidence:** every burst has 1D ResNet (`predict_1d_only`), 2D CNN
  (`predict_2d_only`), Fusion (calibrated 0.65/0.35, T=1.5), XGBoost symbol-rate
  candidates and direct per-model probabilities. 22/22 blocks verified.
- **R1.4 disclosure:** live RF came from a **remote public KiwiSDR** over plain
  WebSocket (receive-only; no local RTL-SDR). A/B/C are clearly labelled
  `RECORDED OTA REPLAY`. Triage estimates on live/OTA signals are hypotheses (no
  reference labels); e.g. POCSAG is `UNKNOWN` and live HF bands are `UNKNOWN`/
  low-confidence OOK. Accuracy is quantified only in R2.

## 2. R2 — benchmark configuration

| Item | Value |
|---|---|
| Run ID | `r2-official-20261219-151329-379f45` |
| Mode | official (not quick diagnostic) |
| Captures | 324 signal + 18 OOD = 342 |
| Modulations (9) | BPSK, QPSK, 8PSK, 2-FSK, 4-FSK, MSK, 16QAM, OOK, 4-ASK |
| SNR levels | 0, 5, 10, 12, 15, 20 dB |
| Per cell | 6 captures (9 × 6 × 6 = 324) |
| Seed | `20261219` (training reference seed 42) |
| Capture | 4,096 samples @ 192 kSa/s, 8-byte payload, 2+ full frames |
| Frame | `[SYNC 0x1ACFFC1D 32b][LEN 8b][PAYLOAD 8B][CRC-16-CCITT 16b]`, repeated with random gaps; sync Hamming tolerance 2 bits |
| Impairments | AWGN, CFO ±1.5% Fs, random phase, timing/truncation offset, multipath (50%), IQ gain/phase imbalance, RRC α 0.20–0.45 |
| SPS distribution | 4:52, 6:50, 8:51, 10:51, 12:50, 16:23, 20:24, 24:23 |
| Eligibility | intersection of registry L4 sync + L5 demod capability and current checkpoints' trained/locked classes (9 signal classes); broader 15-class registry preserved |
| Train/eval separation | 0 overlap; SHA-256 of all 324 captures compared against 1,050 existing dataset files; 0 duplicates; GT separate |
| Beam | Top-4 modulations × 24 bauds (base SR/transition + harmonic sub/fractional derivatives), K=48 |
| Receiver search | Primary sync/demod then, if needed, blind-SNR-gated timing/CFO hypotheses (details below) |
| Dataset hash | `5298028295001bb25e2fafbbe469fdec55c3445351a9325be0b60df3a621b0aa` |
| Config hash | `50c10caa5cc77105ff41a46863124b843f72407cafabac45d21f2d7444a62c95` |
| Device | CUDA — NVIDIA GeForce RTX 3050 A Laptop GPU |
| Elapsed | 658.8 s |
| Git | `c1c3340` on `master`, working tree dirty at measurement (deliverable changes) |

**Why 9 classes, not 16?** The checkpoint files contain 16 labels, but the current
training run's `locked_classes` (CSPB.ML.2018R2 + Locked10 synthetic) covers 10:
BPSK, QPSK, 8PSK, 2-FSK, 4-FSK, MSK, 16QAM, OOK, 4-ASK, UNKNOWN. The benchmark uses the
9 signal classes that are both trained and sync/demod eligible. DQPSK, 16PSK, 32QAM,
64QAM, 256QAM and 8-ASK remain in the registry as wider capability but were not trained
in the current checkpoints and are not cherry-picked into the official metrics. This
is documented in [`R2_INTEGRITY_AUDIT.md`](R2_INTEGRITY_AUDIT.md).

### 2.1 Classification accuracy (R2.2)

At **SNR ≥ 10 dB** (216 eligible captures; all retained in denominator):

| Model | Correct | Evaluated | Accuracy | Target | Result |
|---|---:|---:|---:|---:|---|
| 1D ResNet | 200 | 216 | 92.59% | — | measured |
| 2D Spectrogram CNN | 181 | 216 | 83.80% | — | measured |
| **Fusion (deployed)** | **201** | **216** | **93.06%** | **90%** | **PASS** |
| Fusion Top-3 | 216 | 216 | 100.00% | — | measured |

Overall all-SNR: Top-1 83.95%, Top-3 94.75%, macro-F1 85.14%. Per-modulation at
SNR≥10 dB (fusion): BPSK 100.0, QPSK 70.83, 8PSK 66.67, 2-FSK 100.0, 4-FSK 100.0,
MSK 100.0, 16QAM 100.0, OOK 100.0, 4-ASK 100.0. Confusion matrix and accuracy-vs-SNR
plot are generated from the held-out predictions
(`r2_accuracy_vs_snr.png`, `r2_confusion_matrix.png`).

Accuracy vs SNR (Fusion): 0 dB 64.81%, 5 dB 66.67%, 10 dB 90.74%, 12 dB 96.30%,
15 dB 92.59%, 20 dB 92.59%. The 93.06% official number is the pooled count over all 216
captures at SNR≥10 dB, not an average of the per-SNR percentages. All failed
predictions remain in the denominator.

### 2.2 End-to-end CRC-16 recovery at SNR ≥ 12 dB (R2.3)

Primary path: **Top-48 evidence beam** with the blind receiver search described below.
Frame = sync + LEN + 8-byte payload + CRC-16-CCITT; CRC computed from recovered
demodulated bits only; transmitted payload/bits are never substituted; no FEC/interleaving
is claimed.

| Modulation | Eligible | CRC pass | CRC fail | Frame not found | CRC rate | Exact payload | Threshold | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| BPSK | 18 | 18 | 0 | 0 | 100.00% | 100.00% | 80% | **PASS** |
| QPSK | 18 | 17 | 0 | 1 | 94.44% | 94.44% | 80% | **PASS** |
| 8PSK | 18 | 15 | 1 | 2 | 83.33% | 83.33% | 80% | **PASS** |
| 2-FSK | 18 | 17 | 0 | 1 | 94.44% | 94.44% | 80% | **PASS** |
| 4-FSK | 18 | 16 | 2 | 0 | 88.89% | 88.89% | 80% | **PASS** |
| MSK | 18 | 15 | 3 | 0 | 83.33% | 83.33% | 80% | **PASS** |
| 16QAM | 18 | 17 | 0 | 1 | 94.44% | 94.44% | 80% | **PASS** |
| OOK | 18 | 17 | 1 | 0 | 94.44% | 94.44% | 80% | **PASS** |
| 4-ASK | 18 | 16 | 1 | 1 | 88.89% | 88.89% | 80% | **PASS** |
| **Overall** | **162** | **148** | **8** | **6** | **91.36%** | **91.36%** | — | **9/9 PASS** |

- **R2.3 verdict: PASS.** Every modulation clears the 80% per-modulation floor; the
  tightest are 8PSK and MSK at 83.33%. All 162 eligible captures remain in the
  denominator; the 8 failed and 6 frame-not-found captures are shown, not hidden.
- **False positives:** 0 CRC passes with payload mismatch; **0/18** OOD captures produced
  a CRC pass; OOD false-positive rate 0.0%. CRC-16-CCITT canary `"123456789" → 0x29B1`
  and corrupted-bit rejection validated in the integrity audit.
- CRC vs SNR (Top-K): 0 dB 11.11%, 5 dB 31.48%, 10 dB 75.93%, 12 dB 87.04%, 15 dB
  92.59%, 20 dB 94.44%. Per-modulation bar chart and CRC-vs-SNR graph are in the UI.
- **What changed to make recovery work:**
  - **8PSK CFO:** 8th-power CFO detector (the 4th-power detector leaves two BPSK-like
    tones and frequently locks far off).
  - **ASK/OOK:** 2nd-order Costas detector for real-axis ASK/OOK constellations;
    early OOK adaptive threshold variants.
  - **FSK/MSK:** per-symbol instantaneous-frequency tones are carried from the FSK
    synchronizer into a tone-level demodulator (learned 2/4-level centroids), avoiding
    the 4-FSK phase-difference alias.
  - **Blind timing search:** up to 8 open-loop timing phases for the higher-order linear
    families (CRC-validated; primary receiver still first).
  - **Beam:** 24 baud hypotheses (SR/transition base plus generic ×0.5/×2/×1/3/×3/×0.75/
    ×4/3/×2/3/×1.5/×0.25/×4/×0.8/×1.25 harmonic derivatives), K=48.
  - **8PSK alternative CFO:** 4th-power and spectral CFO hypotheses are also tested as
    part of the CRC-validated search.
  - Search is gated by a blind spectral SNR estimate (<10 dB → primary receiver only)
    and bounded by modulation/baud rank, keeping the run finite. All choices are blind;
    no GT/payload is used.
- Remaining failures are real: 8PSK (1 CRC fail, 2 frame-not-found), MSK (3 CRC fail),
  4-FSK (2 CRC fail), OOK (1 CRC fail), 4-ASK (1+1), QPSK/2-FSK/16QAM each 1 frame-not-
  found. They remain in the denominator.

### 2.3 Top-1 vs Top-K beam (R2.4)

Controlled comparison on the **same 324 captures**, same checkpoints, preprocessing,
candidate-generation inputs, frame profile, receiver search and CRC validation. Mode A
evaluates only the highest-priority candidate; Mode B evaluates ranked candidates from a
K=48 beam and selects the winner strictly by CRC/payload evidence. No ground truth is used
to select.

| Metric (SNR ≥ 12 dB, n=162) | Top-1 only | Top-48 beam | Improvement |
|---|---:|---:|---:|
| CRC pass | 29/162 = **17.90%** | 148/162 = **91.36%** | **+73.46 pp** absolute |
| Exact payload recovery | 17.90% | 91.36% | +73.46 pp |
| Relative improvement | — | — | **+410.39%** (baseline nonzero) |
| False-positive validations | 0 | 0 | 0 |
| Candidates evaluated (all 324 captures) | 324 | 7,029 (avg 21.69/capture) | — |
| Avg recovery latency / capture | 111.88 ms | 1,505.64 ms | +1,393.76 ms |
| Captures rescued by beam | — | 119 | — |

All-SNR (324 captures): Top-1 36/324 = 11.11% → Top-48 212/324 = 65.43% (+54.32 pp;
relative +488.93%). Per-modulation beam gain at SNR≥12 (Top-1 → Top-K):
BPSK 33.33→100.00, QPSK 22.22→94.44, 8PSK 22.22→83.33, 2-FSK 11.11→94.44,
4-FSK 0.00→88.89, MSK 11.11→83.33, 16QAM 27.78→94.44, OOK 16.67→94.44,
4-ASK 16.67→88.89. No modulations regressed.

**R2.4 verdict: VERIFIED** — a genuine, controlled, actual-CRC comparison with positive
improvement and no false-positive regression. The larger beam materially raises recovery;
its cost is shown in latency and candidate count. It does not recover every capture.

### 2.4 Single-capture demonstration (illustrative, not aggregate performance)

- **Verified success:** `cap_0001`, reference QPSK @ 20 dB, true baud 9,600 Bd, CFO
  +1,246.9 Hz, payload `39574c4171386545`, CRC `0xB33A`. Blind fusion predicts QPSK;
  Top-1 candidate fails CRC; the Top-K beam finds QPSK @ 9,617.14 Hz at rank 3 and
  returns CRC PASS with the exact payload. This is a beam rescue, not a fabricated
  payload; ground truth is hidden until REVEAL and compared post-hoc.
- **Difficult capture:** `cap_0003`, reference 4-ASK @ 0 dB, true baud 16,000 Bd, CFO
  +80.2 Hz. All 48 candidates fail CRC in the current run; reference payload
  `6c5178413c3f6072` is not recovered. Shown honestly as a limitation.

---

## 3. Reproducibility & provenance

- R2 official artifact (`r2_benchmark_official.json`) records: run ID, git commit
  `c1c3340` (dirty at measurement), branch `master`, dirty-state flag, seed,
  dataset/config/checkpoint SHA-256, Python/dependency versions, CUDA device, timestamps,
  per-capture rows, OOD rows, candidate traces for the demo captures, and audit results.
- Checkpoint hashes (current, matching `models/model_manifest.json`):
  - 1D ResNet `checkpoints/astra_resnet1d_v2.pt` — `449234156e5271f5…`
  - 2D CNN `checkpoints/astra_spectrogram_cnn_v2.pt` — `510565ba69df104e…`
  - Fusion calibration `checkpoints/fusion_calibration.json` — `5e01618461f6ddc1…`
  - Symbol-rate ranker `checkpoints/symbol_rate_ranker.joblib` — `d9d473a06dcfdb27…`
  - Pipeline scorer `checkpoints/pipeline_scorer_xgb/xgboost_model.json` — `c4b8ebc27512decc…`
- **Historical artefacts are not substituted for these results.** Earlier
  `outputs/r2_benchmark/*` and `outputs/r2_full_recovery/*` runs used different
  generators/class sets and were audited; the current official run uses its own fresh
  dataset, fixed seed, independent payloads and separated ground truth. See
  `R2_INTEGRITY_AUDIT.md` and `outputs/mentor_demo/r2_independent_verification.json`
  (22/22 checks pass).
- Dataset generation, blind inference and independent evaluation are separated:
  `blind_manifest.json` has only anonymous IDs/paths/sample rate/length/dtype/SHA-256;
  `ground_truth.json` is a separate file; inference functions take only IQ + sample rate
  + legitimate sampling metadata. Candidate modulation hypotheses are restricted to the
  deployed trained/eligible classes; baud candidates come from the blind symbol-rate
  estimator/transition estimator plus generic harmonic derivatives; recovered payload
  bytes are accepted only on a recomputed CRC-16 pass.
- **Blind SNR gate:** `SignalInvestigationEngine.estimate_spectral_metrics` (Welch PSD
  noise-floor estimate) is computed from IQ only and used solely to decide whether to run
  the exhaustive timing/CFO search; it never enters modulation/CRC scoring. Its purpose
  and threshold are recorded in code and the artifact. Primary receiver results are
  always computed regardless of the gate.

## 4. Known limitations

1. **R2 is synthetic** (framing-aware training-matched channel model); it is not an
   over-the-air accuracy claim. OOD captures are noise/CW/chirp only.
2. **Residual R2.3 failures:** 8PSK 15/18 (3 failures: 1 CRC fail, 2 frame-not-found),
   MSK 15/18 (3 CRC fail), 4-FSK 16/18 (2 CRC fail), OOK 17/18, 4-ASK 16/18, plus one
   frame-not-found each for QPSK, 2-FSK and 16QAM. 8PSK and MSK are closest to the 80%
   line (83.33%).
3. **Beam cost:** K=48 and the receiver search raise average per-capture recovery latency
   from 111.88 ms (Top-1) to 1,505.64 ms (Top-K) at SNR≥12; the benchmark run takes
   658.8 s. This is acceptable for batch evidence but not a low-latency claim.
4. **SNR gate is an approximation:** the blind spectral SNR estimate can read high on
   some 10 dB captures and low on some others; it gates only the exhaustive search, not
   the primary result. It is not used for R2.2/R2.3 scoring.
5. Fusion accuracy at low SNR is below 1D ResNet at 0/5 dB (64.81/66.67% vs 85.19%);
   the deployed rule passes at SNR≥10 dB but low-SNR behaviour needs tuning.
6. R1 live RF is from a **remote public KiwiSDR**; no local RTL-SDR is attached.
   Recorded A/B/C replays are not live RF. Live content was not protocol-decoded.
7. The benchmark's 9-class scope is limited by what the current checkpoints were
   trained on; the registry's wider 15-class capability is preserved but untrained
   classes are not scored.
8. R2.4's beam gain is real but recovery quality/timing remains the bottleneck; the
   beam increases per-capture latency and candidate count.

## 5. Next work

- Push recovery above the 80% floor on the remaining 14 captures (8PSK/MSK/4-FSK edges),
  especially multi-path/frequency-selective cases and MSK timing.
- Tune fusion at low SNR (0–5 dB) and re-validate on fresh seeds.
- If a local RTL-SDR dongle is available, add a true local live capture and keep the
  same honest labelling; the remote KiwiSDR path remains as fallback.
- Optionally widen the benchmark to the remaining trained/eligible classes after
  training them (DQPSK, 16PSK, 32QAM, 64QAM, 256QAM, 8-ASK).
