# ASTRA — Authoritative Experimental Results (`HWA26-WM33`)

Back to [`README.md`](README.md) · Evidence map: [`EVIDENCE.md`](EVIDENCE.md)

Every metric below is extracted directly from machine-readable artifacts in this repository.

## 1. R2 Official Blind Recovery Benchmark (`outputs/mentor_demo/r2_benchmark_official.json`)

- **Run ID:** `r2-official-20261219-151329-379f45` (`is_official_evidence: true`)
- **Dataset hash:** `5298028295001bb25e2fafbbe469fdec55c3445351a9325be0b60df3a621b0aa`
- **Random seed:** `20261219` · **Elapsed:** `658.76 s` · **Processing failures:** `0`
- **Scope:** `324` signal captures (`9` modulations × `6` SNR levels `[0, 5, 10, 12, 15, 20] dB` × `6`/cell) + `18` OOD captures (`noise`/`CW`/`chirp`), `324` unique payloads, `0` duplicates, separate ground truth.

### 1.1 Headline Metrics
- **Modulation Top-1 overall (`n=324`):** **`83.95%`** (`272 / 324`) · Macro-F1: Fusion `85.14%`, ResNet1D `90.31%`, Spectrogram2D `82.00%`
- **Modulation Top-1 @ SNR >= 10 dB (`n=216`, R2.2 target >= 90%):** **`93.06%`** (`201 / 216`) — **PASS**
- **Overall CRC-16 pass & exact payload @ SNR >= 12 dB (`n=162`, R2.3 target >= 80%/mod):** **`91.36%`** (`148 / 162`) — **PASS**
- **Top-1 vs. Top-K (`K=48`) CRC-16 pass @ SNR >= 12 dB (R2.4):** **`17.90%` → `91.36%` (`+73.46 pp`)** — **PASS**
- **OOD (`UNKNOWN`) rejection (`n=18`, reported separately):** **`100.0%`** (`18 / 18`)

### 1.2 Accuracy vs. SNR Breakdown (`n=54` per SNR level)

| SNR (dB) | ResNet1D Top-1 | Spectrogram2D Top-1 | Fusion Top-1 | Fusion Top-3 |
|---:|---:|---:|---:|---:|
| `0` | `85.19%` (`46/54`) | `68.52%` (`37/54`) | `64.81%` (`35/54`) | `83.33%` (`45/54`) |
| `5` | `85.19%` (`46/54`) | `88.89%` (`48/54`) | `66.67%` (`36/54`) | `85.19%` (`46/54`) |
| `10` | `88.89%` (`48/54`) | `81.48%` (`44/54`) | **`90.74%`** (`49/54`) | **`100.0%`** (`54/54`) |
| `12` | `96.30%` (`52/54`) | `85.19%` (`46/54`) | **`96.30%`** (`52/54`) | **`100.0%`** (`54/54`) |
| `15` | `92.59%` (`50/54`) | `79.63%` (`43/54`) | **`92.59%`** (`50/54`) | **`100.0%`** (`54/54`) |
| `20` | `92.59%` (`50/54`) | `88.89%` (`48/54`) | **`92.59%`** (`50/54`) | **`100.0%`** (`54/54`) |

![R2 Accuracy vs SNR](docs/final/graphs/r2_accuracy_vs_snr.png)

### 1.3 Per-Modulation CRC-16 Pass Rate @ SNR >= 12 dB (`n=18` per mod)

| Modulation | CRC-16 Pass Rate | Target | Status |
|---|---:|---:|---|
| `BPSK` | **`100.00%`** (`18/18`) | `>= 80%` | PASS |
| `QPSK` | **`94.44%`** (`17/18`) | `>= 80%` | PASS |
| `2-FSK` | **`94.44%`** (`17/18`) | `>= 80%` | PASS |
| `16QAM` | **`94.44%`** (`17/18`) | `>= 80%` | PASS |
| `OOK` | **`94.44%`** (`17/18`) | `>= 80%` | PASS |
| `4-FSK` | **`88.89%`** (`16/18`) | `>= 80%` | PASS |
| `4-ASK` | **`88.89%`** (`16/18`) | `>= 80%` | PASS |
| `8PSK` | **`83.33%`** (`15/18`) | `>= 80%` | PASS |
| `MSK` | **`83.33%`** (`15/18`) | `>= 80%` | PASS |

![R2 Per-Modulation CRC](docs/final/graphs/r2_per_mod_crc.png)

![R2 Top-K vs Top-1](docs/final/graphs/r2_topk_vs_top1.png)

## 2. R1 Live Triage Latency (`outputs/mentor_demo/r1_measurements.json`)

- **Run ID:** `r1_20261219T124917Z` · **Total bursts:** `22` (`22/22 <= 10.0 s`)

| Source Slot | Classification | Bursts | Max Capture-to-Triage (s) | Mean (s) |
|---|---|---:|---:|---:|
| `ota_433920khz_ism_hdsdr` (A) | RECORDED OTA REPLAY | `6` | **`2.43 s`** | `1.57 s` |
| `ota_pocsag_2fsk_128khz` (B) | RECORDED OTA REPLAY | `2` | **`1.64 s`** | `1.29 s` |
| `ota_410850khz_uhf_telemetry` (C) | RECORDED OTA REPLAY | `10` | **`1.26 s`** | `0.94 s` |
| `live_kiwisdr_14074khz` (L1) | LIVE SDR | `2` | **`0.60 s`** | `0.59 s` |
| `live_kiwisdr_10000khz` (L2) | LIVE SDR | `1` | **`1.13 s`** | `1.13 s` |
| `live_kiwisdr_15000khz` (L3) | LIVE SDR | `1` | **`1.16 s`** | `1.16 s` |

![R1 Triage Latency](docs/final/graphs/r1_triage_latency.png)

## 3. R3 Batch-50 & NFR Performance / Coverage
- **Batch-50 (`docs/r3_demo/batch_50_output/batch_summary.json`):** `50` real contiguous OTA slices, `67.35 s`, `0` errors, `0/50` CRC passes (unframed OTA slices do not carry ASTRA's CRC-16 frame format).
- **1 s @ 1 MS/s CPU (`outputs/cpu_1msps_perf.json`):** `1,000,000` samples, burst detected at `419,780..436,518` (true `420,000`), triage **`776.78 ms`**, total CPU **`0.898 s`** (`meets_30s_nfr: true`, `meets_10s_triage: true`). Full recovery script `scripts/perf_r5_1msps.py`: `19.69 s` (`< 30 s`).
- **Automated coverage (`phase2/tests --cov=phase2`):** **`35/35` passed, `79%` coverage** (`6,137` statements, `1,259` missed).
- **Protocol plugins & blind chain (`astra_protocols/tests/test_protocols.py`):** **`11/11` passed** (`6.87 s`).
  - Real `you_captured_correctly_morse.wav` → **`CW_MORSE` (`conf=0.99`, `15.0 WPM`)**: `'YOU CAPTURED CORRECTLY'`
  - Real `you_captured_correctly_fsk.wav` → **`AFSK_ASCII` (`conf=0.99`, `300 baud`)**: `'YOU CAPTURED CORRECTLY'` ×3
  - Real `recordings/ota/r1_b_pocsag_2fsk_128khz.wav` (`uint8` IQ, `128 kHz`) → **`POCSAG` (`CRC_PASS`, `16/16` BCH(31,21))**: `'Unit: WEST2 Job # 1046-1-2015/0 Responded:'`
- **GUI & CI tests:** `astra_gui/tests` **`13/13` passed**; `tests/test_smoke.py` + `phase2/tests/test_r4_security.py` **`20/20` passed**.
- **R5 360 px Accessibility Audit (`scripts/audit_r5_accessibility.py`):** **`100.0/100`** (`18/18` checks, `0` critical issues).
