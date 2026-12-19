# Mentor Connect 02 — Phase 2 Demonstration Evidence

| Read this first | Link |
|---|---|
| 5-minute click-by-click script | [`MENTOR_DEMO_GUIDE.md`](MENTOR_DEMO_GUIDE.md) |
| Results, numbers, limitations, next work | [`RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md) |
| Full R1 methodology & provenance | [`R1_EVIDENCE.md`](R1_EVIDENCE.md) |
| R2 blind-integrity audit | [`R2_INTEGRITY_AUDIT.md`](R2_INTEGRITY_AUDIT.md) |
| Machine-readable verification table | [`REQUIREMENTS_VERIFICATION.md`](REQUIREMENTS_VERIFICATION.md) → [`requirements.json`](../../outputs/mentor_demo/requirements.json) |
| Tests / UI flows executed | [`VERIFICATION_LOG.md`](VERIFICATION_LOG.md) |

## One-command launch

```powershell
# from C:\Users\srira\Downloads\ASTRA_SIH
.\start_mentor_demo.ps1
```

The script validates dependencies + checkpoint SHA-256 hashes and opens the existing
ASTRA PySide6 desktop app directly in **PHASE 2 — MENTOR DEMONSTRATION**. No backend,
training or benchmark is started at launch. The normal workstation is still available
(`python -m astra_gui.main`); its top bar has the cyan **PHASE 2 — MENTOR DEMO** button.
`.\start_mentor_demo.ps1 -ValidateOnly` runs only the pre-flight.

## Current result

**8 VERIFIED · 0 PARTIAL · 0 FAILED · 0 NOT TESTED**

- **R1.1–R1.4 VERIFIED** — real OTA replay (3 sources) + 3 distinct live KiwiSDR RF
  transmissions; 22 bursts auto-detected/triaged; max capture→triage **2.43 s** (target
  10 s). Remote public KiwiSDR; **no local RTL-SDR** is attached or claimed.
- **R2.1 VERIFIED** — 324 impaired signal captures + 18 OOD, 9 modulations, SNR 0–20 dB,
  fixed seed 20261219, independent payloads, separate ground truth, 0 overlap.
- **R2.2 VERIFIED** — Fusion **93.06%** (201/216) at SNR≥10 dB; 1D ResNet 92.59%;
  2D CNN 83.80%; Top-3 100%; accuracy-vs-SNR + confusion matrix.
- **R2.3 VERIFIED** — per-modulation CRC ≥80% at SNR≥12 dB: **9/9 modulations pass**;
  overall **91.36%** (148/162); 8PSK and MSK are the tightest at 83.33%; 0 false positives.
- **R2.4 VERIFIED** — controlled Top-1 vs Top-48 beam: **17.90% → 91.36%**
  (**+73.46 pp**, relative **+410.39%**), 119 captures rescued, 0 false positives.

Full detail, per-modulation numbers, benchmark configuration and limitations are in
[`RESULTS_SUMMARY.md`](RESULTS_SUMMARY.md).

## Where the evidence lives

| Path | What it is |
|---|---|
| [`outputs/mentor_demo/requirements.json`](../../outputs/mentor_demo/requirements.json) | **Authoritative** 8-check verification table consumed by the UI |
| [`outputs/mentor_demo/r1_measurements.json`](../../outputs/mentor_demo/r1_measurements.json) | R1 run artifact: sources, live transmissions, bursts, queue rows, timings, model evidence, provenance |
| [`outputs/mentor_demo/r1_waveforms.png`](../../outputs/mentor_demo/r1_waveforms.png) | R1 waveform/power evidence figure |
| [`outputs/mentor_demo/r2_benchmark_official.json`](../../outputs/mentor_demo/r2_benchmark_official.json) | R2 official run: dataset config, classification, recovery, Top-K, per-capture rows, candidate traces, provenance, audit |
| [`outputs/mentor_demo/r2_captures_official.csv`](../../outputs/mentor_demo/r2_captures_official.csv) | 324 per-capture rows |
| [`outputs/mentor_demo/r2_accuracy_vs_snr.png`](../../outputs/mentor_demo/r2_accuracy_vs_snr.png) · [`r2_confusion_matrix.png`](../../outputs/mentor_demo/r2_confusion_matrix.png) | R2.2 mandatory graphs |
| [`outputs/mentor_demo/r2_per_mod_crc_snr_ge_12.png`](../../outputs/mentor_demo/r2_per_mod_crc_snr_ge_12.png) · [`r2_crc_vs_snr.png`](../../outputs/mentor_demo/r2_crc_vs_snr.png) | R2.3 graphs |
| [`outputs/mentor_demo/r2_topk_overall.png`](../../outputs/mentor_demo/r2_topk_overall.png) · [`r2_topk_per_mod.png`](../../outputs/mentor_demo/r2_topk_per_mod.png) | R2.4 mandatory graphs |
| [`outputs/mentor_demo/r2_evidence/`](../../outputs/mentor_demo/r2_evidence/) | Curated success (`cap_0001`) and difficult (`cap_0003`) capture evidence (JSON/PNG/IQ) |
| [`outputs/mentor_demo/benchmark_dataset/`](../../outputs/mentor_demo/benchmark_dataset/) | Persisted captures, blind manifest, separate ground truth, dataset manifest |
| [`recordings/ota/manifest.json`](../../recordings/ota/manifest.json) | R1 OTA recording provenance (URLs, devices, dates, SHA-256, attribution) |
| [`outputs/mentor_demo/r1_independent_verification.json`](../../outputs/mentor_demo/r1_independent_verification.json) | Independent R1 recomputation (28/28 checks) |
| [`outputs/mentor_demo/r2_independent_verification.json`](../../outputs/mentor_demo/r2_independent_verification.json) | Independent R2 recomputation / blind-integrity checks (22/22 pass; includes R2.3 per-modulation check) |
| [`outputs/mentor_demo/quick/`](../../outputs/mentor_demo/quick/) | Quick diagnostic (clearly **not official**; smoke check only) |
| [`outputs/mentor_demo/ui/`](../../outputs/mentor_demo/ui/) | Rehearsal screenshots (`desktop_start_script.png`, `final_*.png`, `demo_*.png`) |

## Re-run / verify commands

```powershell
# Independent verification of saved evidence
.\.venv\Scripts\python.exe scripts\verify_mentor_r1_evidence.py
.\.venv\Scripts\python.exe scripts\verify_mentor_r2_evidence.py

# Rebuild the authoritative requirements table from artifacts
.\.venv\Scripts\python.exe scripts\build_mentor_requirements.py

# Re-run R1 (recorded A/B/C + live KiwiSDR; ~100 s)
.\.venv\Scripts\python.exe scripts\run_r1_mentor_demo.py
#   offline recorded-only: ... --no-live-transmissions --no-kiwisdr-probe

# Re-run official R2 (~11–12 min, GPU, includes CRC-validated receiver search) — do not run during the review unless asked
.\.venv\Scripts\python.exe scripts\run_mentor_r2_benchmark.py --mode official

# Tests
.\.venv\Scripts\python.exe -m pytest astra_gui/tests phase2/tests -q
```

## Repository state / provenance note

The R1 measurement was generated on its earlier run (`r1_20261219T124917Z`); the R2
measurement was generated on base commit `c1c3340` with uncommitted deliverable changes
(`git_dirty=true` is recorded in the R2 provenance). The verified changes were committed
afterwards; the evidence remains reproducible from the tree while the artifact honestly
records the exact working-tree state at measurement time. R2's `run_id`
(`r2-official-20261219-151329-379f45`), dataset/config hashes and checkpoint SHA-256
values are the authoritative identifiers for the measurement; do not substitute an older
run's numbers.

## Important honesty notes

- **No local RTL-SDR/USB SDR hardware** is present. `LIVE SDR` evidence is from a
  **remote public KiwiSDR** (receive-only network SDR); A/B/C are **recorded OTA
  replays** and are labelled as such. Synthetic test captures are labelled
  `SYNTHETIC TEST CAPTURE` and excluded from real-transmission evidence.
- **R2 is synthetic**, using the training-matched framing-aware channel model; it is
  not an over-the-air accuracy claim. OOD captures (noise/CW/chirp) are reported
  separately and excluded from accuracy/CRC denominators.
- **R2.3 now passes 9/9**, but residual failures remain (14 of 162 at SNR≥12; 8 CRC
  failures and 6 frame-not-found, including 3 MSK, 3 8PSK and 2 4-FSK). They remain in
  the denominator and are visible in the UI.
- **R2.4's +73.46 pp** is a measured beam gain, not a claim that recovery is solved; it
  costs 1,505.64 ms/capture in the Top-48 beam versus 111.88 ms for Top-1.
- Historical runs under `outputs/r2_benchmark/` and `outputs/r2_full_recovery/` used
  different generators/classes and are **not** presented as results of the current
  checkpoints. Current checkpoint hashes are in `models/model_manifest.json` and the R2
  artifact provenance.
