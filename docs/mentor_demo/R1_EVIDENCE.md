# R1 — Near-Real-Time Signal Triage: Evidence & Methodology

**Status: R1.1 VERIFIED · R1.2 VERIFIED · R1.3 VERIFIED · R1.4 VERIFIED**
**Run:** `r1_20261219T124917Z` · generated `2026-12-19T12:49:17Z` (UTC)
**Artifact:** [`outputs/mentor_demo/r1_measurements.json`](../../outputs/mentor_demo/r1_measurements.json) ·
**Waveform evidence:** [`outputs/mentor_demo/r1_waveforms.png`](../../outputs/mentor_demo/r1_waveforms.png) ·
**Provenance:** [`recordings/ota/manifest.json`](../../recordings/ota/manifest.json) ·
**Independent check:** [`outputs/mentor_demo/r1_independent_verification.json`](../../outputs/mentor_demo/r1_independent_verification.json) (28/28 checks passed)

> **Honest disclosure:** No local RTL-SDR/USB SDR is attached to this machine
> (no `pyrtlsdr`/SoapySDR module, no `rtl_sdr`/`rtl_test` tool, no USB PnP match).
> Three genuine **recorded OTA replays** (A/B/C) are the primary R1 sources.
> In addition, **three distinct live RF transmissions** were received in real time
> from a **remote public KiwiSDR network receiver** (receive-only over the internet;
> `kiwisdr.owdjim.gen.nz:8073`), not from a local RTL-SDR. Recorded replay is never
> labelled live RF. The UI shows both categories separately.

---

## 1. Sources

### 1.1 Recorded OTA replay (A / B / C) — genuine off-air recordings

| Slot | Source ID | Signal / recording | Center freq. | Sample rate | Duration | Samples | SHA-256 (first 12) |
|---|---|---|---|---|---:|---:|---:|---|
| A | `ota_433920khz_ism_hdsdr` | 433.92 MHz ISM burst device (OOK), HDSDR IF recording, 2023-06-10, uploaded by ZachMan | 433.920 MHz | 192,000 Sa/s | 6.965 s | 1,337,278 | `2a04553f8bf9` |
| B | `ota_pocsag_2fsk_128khz` | POCSAG 2-FSK paging capture, 128 kHz IQ, uploaded 2015-02-10 by Admin | **not stated by uploader** (page lists 25 MHz / 932 MHz bands; capture tuned ~10.2 kHz off center) | 128,000 Sa/s | 16.364 s | 2,094,592 | `a5ea9a0ad244` |
| C | `ota_410850khz_uhf_telemetry` | 410.85 MHz UHF periodic burst telemetry, SDRSharp IQ, 2019-10-12, uploaded by Griffonboi | 410.850 MHz | 43,750 Sa/s | 15.518 s | 678,912 | `84b44bd3668e` |

All three are real off-air recordings downloaded from the Signal Identification Wiki
(Sigidwiki; source URLs in `recordings/ota/manifest.json`). SHA-256 of each local file
was verified against the provenance manifest. The files are used as public
research/educational reference recordings with attribution; Sigidwiki's file pages do
not state an explicit per-file license (recorded in the manifest; verify redistribution
terms with Sigidwiki/uploader before reuse).

Replay is paced to each recording's original sample rate. Measured replay-speed ratios
were **0.999–1.000** (wall time vs capture duration; small scheduling jitter only).
The original IQ samples pass through the real streaming pipeline; there is no
progress-bar-only simulation.

### 1.2 Live RF captures (L1 / L2 / L3) — genuine live reception

Received on 2026-12-19 from **remote public KiwiSDR `kiwisdr.owdjim.gen.nz:8073`**
(plain `ws`, receive-only, 12 kHz complex baseband IQ). These are **live RF**,
not recorded replay.

| Slot | Tuned frequency | Capture window (UTC) | IQ samples | Observed rate | Bursts / triaged | Dominant triage | Max capture→triage |
|---|---:|---|---:|---:|---:|---|---:|
| L1 | 14.074 MHz (20 m FT8/digital) | 12:48:45.832 → 12:48:54.222 | 87,380 | 12,083.8 Hz | 2 / 2 | UNKNOWN | 596.69 ms |
| L2 | 10.000 MHz (HF time-signal band) | 12:48:56.579 → 12:49:04.982 | 87,894 | 12,299.5 Hz | 1 / 1 | OOK | 1,128.81 ms |
| L3 | 15.000 MHz (HF time-signal band) | 12:49:08.084 → 12:49:16.483 | 87,380 | 12,067.7 Hz | 1 / 1 | UNKNOWN | 1,164.49 ms |

Distinctness is evidenced by different tuned frequencies, different capture windows,
different sample counts and distinct first-sample SHA-256 fingerprints recorded in
`live_transmissions[*].live_evidence.first_samples_sha256` (verified distinct by
`scripts/verify_mentor_r1_evidence.py`).
The `live_check` object validates non-zero IQ, near-12 kHz effective rate, sufficient
duration and distinctness; `valid_for_r14 = true` for all three.

**Live-content limitation:** the live transmissions were not protocol-decoded to confirm
their content (e.g. FT8 callsign or WWV time code). Triage outputs for live captures are
modulation/baud/CFO/SNR hypotheses from real signal processing and models; R1.4 asks
that real transmissions be **processed live**, which is what is evidenced here.
R2 measures accuracy against synthetic ground truth.

The synthetic `full_verification_suite/2fsk_snr20db_v3.wav` reference is kept
**separate** as `SYNTHETIC TEST CAPTURE` and is never counted as real OTA or as one of
A/B/C/L1–L3.

---

## 2. Streaming, automatic burst detection and queue

Pipeline (all real):

```
DeclaredOTASource / KiwiSDR WebSocket
  → IQChunk stream (paced or live)
  → IQRingBuffer
  → StreamingBurstDetector.feed (energy/squelch; threshold 3.0 dB,
    min 2048, max 65536 samples, hangover 1 chunk; manual_cropping = false)
  → BoundedBurstQueue (producer/consumer threads)
  → consumer: RapidTriageEngine.triage_burst
      → SignalInvestigationEngine (DSP: noise floor, SNR, CFO, bandwidth, burst region)
      → RandomForestSupportEngine (RF family support)
      → ASTRAFusionEngine (multi-window 1D ResNet + 2D Spectrogram CNN + calibrated fusion)
      → SymbolRateEstimator (XGBoost candidate ranker + DSP evidence)
      → direct ASTRAFusionEngine.predict_1d_only / predict_2d_only on window 0
      → per-burst timing + triage card + queue status history
```

**Measured:** 22 bursts auto-detected across 6 streams (3 recorded OTA + 3 live):
A 6, B 2, C 10, L1 2, L2 1, L3 1. 22 queue rows, 0 dropped, max observed queue depth 2.
Every row records `DETECTED → QUEUED → ANALYZING → TRIAGE_READY` timestamp history.
No manual cropping is used. The detector is energy/squelch based; the continuous POCSAG
baseline is treated as the noise floor, so only its stronger segment is segmented (2
bursts). Continuous live HF captures with no threshold crossing use the engine's explicit
`continuous_fallback_flush` emission; this is disclosed, not hidden.

Path-B statuses (`Recovering`, `Completed`, `Failed`) are outside the R1 rapid-triage
scope; the R1 queue stops at `TRIAGE_READY`.

---

## 3. Rapid triage and latency (R1.3)

- **22/22** detected bursts returned modulation, symbol rate, CFO and SNR.
- **22/22** met the ≤10 s target.
- Timing reference: **capture completion = arrival of the burst's last sample**;
  **triage availability = all four estimates available** (after queue wait, DSP, model
  inference, symbol-rate estimation and evidence pass). Arrival-to-triage additionally
  includes the time between the burst's first and last sample being captured.

| Metric (ms) | Mean | Median | P95 | Max |
|---|---:|---:|---:|---:|
| **Capture completion → triage (queue-inclusive)** | **1,129.36** | **975.91** | **2,139.75** | **2,433.75** |
| Arrival → triage | 2,260.22 | 2,099.39 | 2,558.14 | 8,347.71 |
| Queue wait | 232.88 | 0.26 | 1,226.91 | 1,592.16 |
| Burst detection | 136.14 | 41.76 | 465.76 | 472.43 |
| DSP / investigation | 7.21 | 7.21 | 11.05 | 13.73 |
| Model inference | 752.92 | 780.59 | 946.99 | 1,016.86 |
| Symbol-rate estimation | 434.57 | 461.43 | 580.88 | 679.95 |
| Triage compute (sum of stages) | 760.21 | 787.58 | 956.74 | 1,028.05 |
| Evidence pass | 159.04 | 153.88 | 221.45 | 246.00 |

**Target: 10,000 ms → PASS (max 2,433.75 ms; 4.1× margin).**
Queue wait is real and included; model-only inference is not presented as end-to-end
latency. Per-burst timestamps are in
`r1_measurements.json → sources[*].bursts[*].timing` and `live_transmissions[*]`.

### Per-model evidence (R1.3 / R1.4 display)

Every triaged burst carries actual inference evidence blocks:
`model_evidence.resnet_1d` (`ASTRAFusionEngine.predict_1d_only`),
`model_evidence.spectrogram_2d` (`predict_2d_only`), `model_evidence.fusion`
(calibrated 0.65/0.35, T=1.5), `model_evidence.symbol_rate_xgboost`
(`SymbolRateEstimator`, XGBoost ranker) and `model_evidence.fusion_windows`
(per-window probabilities). The UI's `Modulation | 1D ResNet | 2D CNN | Fusion` table is
built solely from those distributions; ranked symbol-rate candidates come from the
XGBoost/DSP evidence. No dataset metadata or reference answer is used in triage.

Representative triage results (all 22 in the artifact):

| Burst | Est. modulation | Conf. | Baud (Hz) | CFO (Hz) | SNR (dB) | Capture→triage (ms) |
|---|---|---:|---:|---:|---:|---:|
| A b0001 (433.92 MHz ISM) | OOK | 0.57 | 7,989.3 | +3,950.7 | 9.9 | 968.2 |
| B b0001 (POCSAG) | UNKNOWN | 0.56 | 8,738.9 | +3,085.2 | 44.8 | 930.9 |
| C b0001 (410.85 MHz) | 2-FSK | 0.51 | 12,769.5 | +505.3 | 60.0 | 1,012.6 |
| L2 b0001 (live 10 MHz) | OOK | 0.34 | 163.4 | −1,135.9 | 4.2 | 1,128.8 |

These are genuine estimates, not accuracy claims. POCSAG is outside the trained class
set and is correctly reported as `UNKNOWN`; live captures at 10/15 MHz are band-limited
HF signals outside the training distribution, so `UNKNOWN` or low-confidence OOK are
honest hypotheses. Accuracy against known ground truth is measured only in R2.

---

## 4. Requirement mapping

| ID | Official requirement | Measured result | Status |
|---|---|---|---|
| **R1.1** | Low-cost SDR or declared recorded OTA feeds ASTRA in near real time | 3 genuine recorded OTA streams (paced 0.999–1.000; 38.85 s input) + 3 live KiwiSDR transmissions (262,654 live IQ samples); provenance/SHA-256 verified; waveform/power evidence | **VERIFIED** |
| **R1.2** | Automatic burst detection + queue without manual cropping | 22 auto-detected bursts, 22 real queue rows, 0 dropped, ordered DETECTED→QUEUED→ANALYZING→TRIAGE_READY, no manual cropping | **VERIFIED** |
| **R1.3** | Modulation, symbol rate, CFO, SNR within 10 s | 22/22 estimates; max queue-inclusive capture→triage 2,433.75 ms; avg 1,129.36 ms | **VERIFIED** |
| **R1.4** | ≥3 distinct real transmissions processed live | 3 distinct live RF transmissions (14.074 / 10.000 / 15.000 MHz) from remote public KiwiSDR + 3 recorded OTA replays; live RF condition established; local RTL-SDR absent and disclosed | **VERIFIED** (remote network SDR; recorded A/B/C are replay, not live RF) |

> R1.1's "low-cost SDR or declared OTA" condition is met by both the genuine declared OTA
> recordings and the remote public KiwiSDR live stream. The remote SDR is **not** a local
> RTL-SDR and is labelled "LIVE SDR (remote public KiwiSDR)" throughout the UI/artifacts.

---

## 5. Limitations and honest caveats

1. **No local RTL-SDR/USB SDR** is attached; local RTL mode is reported as unavailable
   (`available=false`), never simulated.
2. **Live RF source is a remote public KiwiSDR** over the internet; availability depends
   on third-party receivers and network. Three distinct live captures were obtained on
   2026-12-19; if the public host is offline at demonstration time, the **already
   captured** live evidence remains in the artifact and is still inspectable. A new live
   capture requires network.
3. **Recorded OTA replay is not live RF**, even though it is processed "live" through the
   streaming pipeline. The UI labels A/B/C as `RECORDED OTA REPLAY` and L1–L3 as
   `LIVE SDR`.
4. **Triage accuracy is not asserted for real OTA/live signals** (no reference labels).
   POCSAG is `UNKNOWN`; live HF signals may be `UNKNOWN`/low confidence. Only R2 has
   ground truth and accuracy measurements.
5. **Detector is energy/squelch-based.** Continuous transmissions may be split by
   hangover or emitted via the continuous fallback; POCSAG's continuous baseline is only
   partially segmented. This is disclosed in the artifact and UI.
6. **Two live bands (10/15 MHz) are HF time-signal allocations**; content was not
   decoded to confirm the specific emitter. The claim is "three distinct live RF
   transmissions processed live", not "decoded FT8/WWV".
7. **R1.2 status vocabulary:** observed transitions stop at `TRIAGE_READY`; Recoving/
   Completed/Failed belong to Path-B recovery, which is evaluated in R2.

---

## 6. Reproduce

```powershell
# Re-run the complete R1 demo (recorded A/B/C + live KiwiSDR L1–L3; ~100 s):
.\.venv\Scripts\python.exe scripts\run_r1_mentor_demo.py

# Recorded-only (offline, no network):
.\.venv\Scripts\python.exe scripts\run_r1_mentor_demo.py --no-live-transmissions --no-kiwisdr-probe

# Independent verification of the saved artifact:
.\.venv\Scripts\python.exe scripts\verify_mentor_r1_evidence.py
```

The live probe host list and capture plan are in `phase2/mentor_demo/r1_engine.py`
(`DEFAULT_KIWISDR_CANDIDATES`, `DEFAULT_LIVE_TRANSMISSION_PLAN`). No RF transmission is
performed by ASTRA — all SDR operations are receive-only.
