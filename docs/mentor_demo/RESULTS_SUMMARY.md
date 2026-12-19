# ASTRA Phase 2 — Mentor Connect 02 Results Summary

**Generated from artefacts:** R1 run `r1_20261219T124917Z` (`2026-12-19T12:49:17Z`) and
R2 official run `r2-official-20261219-071510-0b63b6` (`2026-12-19T07:15:10Z`).
**Authoritative table:** [`outputs/mentor_demo/requirements.json`](../../outputs/mentor_demo/requirements.json)
· **Markdown mirror:** [`REQUIREMENTS_VERIFICATION.md`](REQUIREMENTS_VERIFICATION.md)
· **Evidence index:** [`README.md`](README.md)

| ID | Official requirement (short) | Target | Actual measured result | Status |
|---|---|---|---|---|
| **R1.1** | SDR or declared recorded OTA feeds ASTRA in near real time | Real IQ streamed with provenance/waveform | 3 genuine recorded OTA replays (38.85 s, 0.999–1.000× real-time) + 3 live KiwiSDR transmissions (262,654 IQ samples); SHA-256 and provenance verified; waveform/power shown | **VERIFIED** |
| **R1.2** | Automatic burst detection + queue, no manual cropping | Detector + real queue | 22 bursts auto-detected across 6 streams (A 6, B 2, C 10, L1 2, L2 1, L3 1); 22 queue rows; 0 dropped; ordered DETECTED→QUEUED→ANALYZING→TRIAGE_READY | **VERIFIED** |
| **R1.3** | Modulation, symbol rate, CFO, SNR within 10 s | ≤10 s queue-inclusive | 22/22 triaged; capture-completion→triage avg **1,129.36 ms**, median **975.91 ms**, p95 **2,139.75 ms**, max **2,433.75 ms**; queue wait max 1,592.16 ms; all four estimates present | **VERIFIED** |
| **R1.4** | ≥3 distinct real transmissions processed live | 3 real live transmissions | **3 distinct live RF transmissions** at 14.074 / 10.000 / 15.000 MHz from remote public KiwiSDR `kiwisdr.owdjim.gen.nz:8073` (receive-only; not local RTL-SDR) + 3 recorded OTA replays A/B/C. Local RTL-SDR absent and disclosed | **VERIFIED** |
| **R2.1** | ≥300 impaired synthetic captures, 8+ modulations, 0–20 dB, fixed seed | ≥300; ≥8 mods; 0–20 dB; seed; independent | **324** signal + 18 OOD captures; **9** modulations; SNR {0,5,10,12,15,20} dB; seed 20261219; 324 unique payloads; 0 duplicates; 0 train/eval overlap; GT separate; dataset hash `5298028295001bb2…` | **VERIFIED** |
| **R2.2** | ≥90% modulation accuracy at SNR ≥10 dB + accuracy-vs-SNR curve | ≥90% Fusion Top-1 | Fusion **201/216 = 93.06%**; 1D ResNet **200/216 = 92.59%**; 2D CNN 181/216 = 83.80%; Top-3 216/216 = 100.00%; overall Top-1 83.95%; macro-F1 85.14%; accuracy-vs-SNR + confusion matrix plotted | **VERIFIED** |
| **R2.3** | CRC pass per modulation ≥80% at SNR ≥12 dB | ≥80% each modulation | Top-12 beam: **82/162 = 50.62%** overall (payload exact 50.62%); **2/9 mods pass**: BPSK 18/18=100%, QPSK 17/18=94.44%; failures: 8PSK 61.11%, 2-FSK 44.44%, 4-FSK 0%, MSK 44.44%, 16QAM 38.89%, OOK 22.22%, 4-ASK 50.00%; 0 false positives | **FAILED** |
| **R2.4** | Top-K beam vs Top-1; improvement reported | Controlled comparison, actual CRC | SNR≥12: Top-1 **21/162 = 12.96%** → Top-12 **82/162 = 50.62%** = **+37.66 pp** (relative **+290.59%**); payload exact 12.96%→50.62%; all-SNR 8.02%→38.27% (+30.25 pp); K=12; 324 vs 2,911 candidates evaluated; avg recovery latency 33.88 → 263.07 ms/capture; 61 captures rescued; 0 false positives | **VERIFIED** |

**Overall: 7 VERIFIED · 0 PARTIAL · 1 FAILED · 0 NOT TESTED.**

The single unmet target is **R2.3** (per-modulation end-to-end CRC recovery ≥80% at
SNR≥12 dB). It is retained and displayed as **FAILED** in the UI; no denominator was
trimmed and no failed capture was removed. R2.4's controlled comparison is verified and
shows a real +37.66 pp gain from the candidate beam without false-positive regression.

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
  WebSocket (receive-only; no local RTL-SDR). This is real live RF reception, not a
  recorded replay. A/B/C are clearly labelled `RECORDED OTA REPLAY`. Triage estimates on
  live/OTA signals are hypotheses (no reference labels); e.g. POCSAG is `UNKNOWN` and
  live HF bands are `UNKNOWN`/low-confidence OOK. Accuracy is quantified only in R2.

## 2. R2 — benchmark configuration

| Item | Value |
|---|---|
| Run ID | `r2-official-20261219-071510-0b63b6` |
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
| Eligibility | intersection of registry L4 sync + L5 demod capability and the current checkpoints' trained/locked classes (9 signal classes); the broader 15-class registry is preserved and not modified |
| Train/eval separation | 0 overlap; SHA-256 of all 324 captures compared against 1,050 existing dataset files; 0 duplicates; GT in separate file |
| Dataset hash | `5298028295001bb25e2fafbbe469fdec55c3445351a9325be0b60df3a621b0aa` |
| Config hash | `50c10caa5cc77105ff41a46863124b843f72407cafabac45d21f2d7444a62c95` |
| Device | CUDA — NVIDIA GeForce RTX 3050 A Laptop GPU |
| Elapsed | 200.6 s |
| Git | `7c38c0f` on `master`, working tree dirty (deliverable changes; recorded in provenance) |

**Why 9 classes, not 16?** The checkpoint classes include 16 labels, but the current
training run's `locked_classes` (CSPB.ML.2018R2 + Locked10 synthetic) covers 10:
BPSK, QPSK, 8PSK, 2-FSK, 4-FSK, MSK, 16QAM, OOK, 4-ASK, UNKNOWN. The benchmark uses the
9 signal classes that are both trained and sync/demod eligible. DQPSK, 16PSK, 32QAM,
64QAM, 256QAM and 8-ASK remain in the registry as wider capability but were not trained
in the current checkpoints and are not cherry-picked into the official metrics. This
discrepancy is documented in [`R2_INTEGRITY_AUDIT.md`](R2_INTEGRITY_AUDIT.md).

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

Primary path: **Top-12 evidence beam**. Frame = sync + LEN + 8-byte payload + CRC-16-CCITT;
CRC computed from recovered demodulated bits only; transmitted payload/bits are never
substituted; no FEC/interleaving is claimed.

| Modulation | Eligible | CRC pass | CRC fail | Frame not found | CRC rate | Exact payload | Threshold | Result |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| BPSK | 18 | 18 | 0 | 0 | 100.00% | 100.00% | 80% | **PASS** |
| QPSK | 18 | 17 | 0 | 1 | 94.44% | 94.44% | 80% | **PASS** |
| 8PSK | 18 | 11 | 0 | 7 | 61.11% | 61.11% | 80% | FAIL |
| 2-FSK | 18 | 8 | 0 | 10 | 44.44% | 44.44% | 80% | FAIL |
| 4-FSK | 18 | 0 | 0 | 18 | 0.00% | 0.00% | 80% | FAIL |
| MSK | 18 | 8 | 0 | 10 | 44.44% | 44.44% | 80% | FAIL |
| 16QAM | 18 | 7 | 0 | 11 | 38.89% | 38.89% | 80% | FAIL |
| OOK | 18 | 4 | 0 | 14 | 22.22% | 22.22% | 80% | FAIL |
| 4-ASK | 18 | 9 | 0 | 9 | 50.00% | 50.00% | 80% | FAIL |
| **Overall** | **162** | **82** | **0** | **80** | **50.62%** | **50.62%** | — | **2/9 PASS** |

- **R2.3 verdict: FAILED.** The requirement is per-modulation ≥80%; only BPSK and QPSK
  meet it. The overall aggregate (50.62%) does not hide per-modulation performance and is
  not used to claim success.
- Failed sync, frame-not-found and processing errors stay in the denominator; here
  `failed=0` and `frame_not_found=80` because no candidate passed CRC, plus 21 top-1
  failures etc. (see CSV).
- **False positives:** 0 CRC passes with payload mismatch; **0/18** OOD captures produced
  a CRC pass; OOD false-positive rate 0.0%. CRC-16-CCITT canary `"123456789" → 0x29B1`
  and corrupted-bit rejection validated in the integrity audit.
- CRC vs SNR (Top-K): 0 dB 5.56%, 5 dB 29.63%, 10 dB 42.59%, 12 dB 48.15%, 15 dB 48.15%,
  20 dB 55.56%. Per-modulation bar chart and CRC-vs-SNR graph are in the UI.
- **Root causes of the gap (honest):** receiver sync/baud tolerance is tight (~±0.5%);
  blind symbol-rate ranking is imperfect (FSK/OOK/4-ASK especially); 4-FSK/MSK/OOK
  discriminator/timing behaviour is fragile in the current ASTRA sync/demod chain; dense
  PSK/QAM phase ambiguity requires multiple phase variants. These are engineering
  limitations, not hidden by removing modulations or trimming failures. See
  `docs/mentor_demo/R2_INTEGRITY_AUDIT.md` and the per-capture CSV.

### 2.3 Top-1 vs Top-K beam (R2.4)

Controlled comparison on the **same 324 captures**, same checkpoints, preprocessing,
candidate-generation inputs, frame profile and CRC validation. Mode A evaluates only the
highest-priority candidate; Mode B evaluates ranked candidates from a K=12 beam and
selects the winner strictly by CRC/payload evidence. No ground truth is used to select.

| Metric (SNR ≥ 12 dB, n=162) | Top-1 only | Top-12 beam | Improvement |
|---|---:|---:|---:|
| CRC pass | 21/162 = **12.96%** | 82/162 = **50.62%** | **+37.66 pp** absolute |
| Exact payload recovery | 12.96% | 50.62% | +37.66 pp |
| Relative improvement | — | — | **+290.59%** (baseline nonzero) |
| False-positive validations | 0 | 0 | 0 |
| Candidates evaluated (all 324 captures) | 324 | 2,911 (avg 8.98/capture) | — |
| Avg recovery latency / capture | 33.88 ms | 263.07 ms | +229.19 ms |
| Captures rescued by beam | — | 61 | — |

All-SNR (324 captures): Top-1 26/324 = 8.02% → Top-12 124/324 = 38.27% (+30.25 pp;
relative +377.18%). Per-modulation beam gain at SNR≥12: BPSK +66.67 pp, QPSK +72.22,
8PSK +44.44, 2-FSK +38.89, 4-FSK +0.00, MSK +33.33, 16QAM +22.22, OOK +22.22,
4-ASK +38.89. No modulations regressed; 4-FSK is 0→0.

**R2.4 verdict: VERIFIED** — a genuine, controlled, actual-CRC comparison with positive
improvement and no false-positive regression. The beam does **not** solve recovery for
4-FSK/OOK/FSK; R2.3 remains failed.

### 2.4 Single-capture demonstration (illustrative, not aggregate performance)

- **Verified success:** `cap_0001`, reference QPSK @ 20 dB, true baud 9,600 Bd, CFO
  +1,246.9 Hz, payload `39574c4171386545`, CRC `0xB33A`. Blind fusion predicts QPSK
  (61.9%); Top-1 candidate fails CRC; the Top-12 beam finds QPSK @ 9,617.14 Hz at rank 3
  and returns CRC PASS with the exact payload. This is a beam rescue, not a fabricated
  payload; ground truth is hidden until REVEAL and compared post-hoc.
- **Difficult capture:** `cap_0003`, reference 4-ASK @ 0 dB, true baud 16,000 Bd, CFO
  +80.2 Hz. Fusion still predicts 4-ASK (78.6%), but **12 candidates** all fail sync/CRC;
  reference payload `6c5178413c3f6072` is not recovered. Shown honestly as a limitation.

---

## 3. Reproducibility & provenance

- R2 official artifact (`r2_benchmark_official.json`) records: run ID, git commit
  `7c38c0f`, branch `master`, dirty-state flag, seed, dataset/config/checkpoint SHA-256,
  Python/dependency versions, CUDA device, timestamps, per-capture rows, OOD rows,
  candidate traces for the demo captures, and audit results.
- The measurement was made while the deliverables were still uncommitted (`git_dirty=true`);
  the verified deliverables were subsequently committed as `9b3b87b` on top of the R3/R4
  commit `16b0205`. This preserves exact run-time provenance while making the evidence
  reproducible from the tree.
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
  (22 checks; 21 pass; the one non-pass is the genuine R2.3 requirement failure; 0
  integrity failures).
- Dataset generation, blind inference and independent evaluation are separated:
  `blind_manifest.json` has only anonymous IDs/paths/sample rate/length/dtype/SHA-256;
  `ground_truth.json` is a separate file; inference functions take only IQ + sample rate
  + legitimate sampling metadata. Candidate modulation hypotheses are restricted to the
  deployed trained/eligible classes; baud candidates come from the blind symbol-rate
  estimator/transition estimator; recovered payload bytes are accepted only on a
  recomputed CRC-16 pass.

## 4. Known limitations

1. **R2.3 is failed** (per-modulation CRC target). 4-FSK 0%, OOK 22%, 16QAM 39%, MSK
   44%, 2-FSK 44%, 4-ASK 50%, 8PSK 61%; only BPSK and QPSK clear 80%.
2. R2 is **synthetic** (framing-aware training-matched channel model); it is not an
   over-the-air accuracy claim. OOD captures are noise/CW/chirp only.
3. Fusion accuracy at low SNR is below 1D ResNet at 0/5 dB (64.81/66.67% vs 85.19%);
   the deployed rule passes at SNR≥10 dB but low-SNR behaviour needs tuning.
4. R1 live RF is from a **remote public KiwiSDR**; no local RTL-SDR is attached.
   Recorded A/B/C replays are not live RF. Live content was not protocol-decoded.
5. Reliability of public KiwiSDR hosts and internet connectivity is outside our control;
   saved live evidence is preserved in the artifact.
6. The benchmark's 9-class scope is limited by what the current checkpoints were
   trained on; the registry's wider 15-class capability is preserved but untrained
   classes are not scored.
7. R2.4's beam gain is real but recovery quality/timing remains the bottleneck; the
   beam increases per-capture latency from ~34 ms to ~263 ms.

## 5. Next work

- Improve blind symbol-rate refinement and FSK/OOK/MSK timing/phase-discriminator
  robustness, and dense-QAM carrier recovery; re-run R2.3 after changes.
- Tune fusion at low SNR (0–5 dB) and re-validate on fresh seeds.
- If a local RTL-SDR dongle is available, add a true local live capture and keep the
  same honest labelling; the remote KiwiSDR path remains as fallback.
- Optionally widen the benchmark to the remaining trained/eligible classes after
  training them (DQPSK, 16PSK, 32QAM, 64QAM, 256QAM, 8-ASK).
