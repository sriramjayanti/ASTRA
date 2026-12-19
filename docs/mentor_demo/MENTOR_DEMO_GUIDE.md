# ASTRA Phase 2 — Five-Minute Mentor Demonstration Guide

**Event:** HackWithAditya 2026 · Mentor Connect 02
**Workspace:** `C:\Users\srira\Downloads\ASTRA_SIH`
**Exact startup command (PowerShell, from the repo root):**

```powershell
.\start_mentor_demo.ps1
```

This uses the existing `.venv`, validates dependencies and checkpoint SHA-256 hashes,
starts the existing PySide6 application with the **PHASE 2 — MENTOR DEMONSTRATION**
workspace open, and loads the verified R1/R2 artifacts from `outputs/mentor_demo/`.
No backend service is required, and no training/benchmark is started automatically.

- Direct equivalent (if you prefer not to use the script):
  `python -m astra_gui.main --mentor` (from `.venv`)
- Normal workstation (existing app, unchanged):
  `python -m astra_gui.main`; then click the cyan **PHASE 2 — MENTOR DEMO** button in
  the top bar.
- Pre-flight only: `.\start_mentor_demo.ps1 -ValidateOnly`

> **Pre-demo state:** R1 artifact = `r1_20261219T124917Z`; R2 official artifact =
> `r2-official-20261219-151329-379f45`; `requirements.json` = 8 VERIFIED, 0 FAILED.
> All evidence is preloaded — no terminal work is needed during the review.

---

## The 5-minute click-by-click route

### 0:00 — Open: Requirement Overview (R1.1–R2.4 at a glance)

1. Launch with `.\start_mentor_demo.ps1`. The **REQUIREMENT OVERVIEW** tab opens
   automatically.
2. Point out the summary tiles: **8 checks · 8 VERIFIED · 0 PARTIAL · 0 FAILED · 0 NOT
   TESTED · 0 RUNNING**.
3. Point out the line *"Authoritative status source: `outputs/mentor_demo/requirements.json`"*
   and the green/amber/red convention (colour always paired with text/icon).
4. Say: *"All eight checks are verified. R2.3 is now 9/9 modulations at ≥80% CRC at
   SNR≥12 dB (overall 91.36%); the tightest are 8PSK and MSK at 83.33%. Fourteen captures
   still fail, and they stay in the denominator. The beam and receiver fixes were
   measured—not assumed."*
5. Click **INSPECT / VIEW EVIDENCE** on **R1.4** or **R2.2** to show a real evidence
   dialog; close it. (Details come from the artifacts, not decorative buttons.)

*Requirement shown:* R1.1, R1.2, R1.3, R1.4, R2.1, R2.2, R2.3, R2.4.

---

### 0:35 — R1 — Live Signal Triage

1. Click the **R1 — LIVE SIGNAL TRIAGE** tab.
2. Show the R1 checklist across the top: **R1.1 VERIFIED · R1.2 VERIFIED · R1.3
   VERIFIED · R1.4 VERIFIED**.
3. Source defaults to **RECORDED OTA REPLAY → [A] 433.92 MHz ISM band burst device (OOK)
   – HDSDR IF recording**. Click **START / REPLAY**.
   - First run loads the models once (~15 s) and then replays 6.965 s of real IQ;
     the UI stays responsive and reports **COMPLETE**.
   - The status banner says *"Real R1 engine run complete — RECORDED OTA REPLAY … 6
     burst(s) detected/triaged"*. This is actual streaming, not a progress-bar
     animation.
4. **Acquisition & controls:** point out source type `RECORDED OTA REPLAY`, identifier,
   sample rate 192.000 kSa/s, centre 433.9200 MHz, 1,337,278 samples, 6.965 s, and the
   actual waveform with detected burst regions overlaid.
   *Evidence for R1.1 and R1.2.*
5. **Burst detection & queue (scroll down):** show the waveform, **Power vs time** chart
   with noise floor (−21.24 dBFS) and threshold (+3.0 dB / −18.24 dBFS) overlays, the
   burst count (6), and the queue table with Start/End/Duration/Samples/Queue Entry/
   Status/Latency/Within 10 s. Click a row (e.g. `…b0001`) to highlight its region.
   - Observed transitions: **DETECTED → QUEUED → ANALYZING → TRIAGE_READY**; 0 dropped.
   - POCSAG is continuous, so the energy detector only segments its stronger segment
     (2 bursts); this limitation is shown, not hidden.
   *Evidence for R1.2.*
6. **Burst triage / model evidence (still scrolled down):** show the selected burst:
   OOK, confidence 56.7%, baud 7.99 kBd, CFO +3950.7 Hz, SNR 9.9 dB, bandwidth 121.69
   kHz, queue-inclusive latency measured in this replay (artifact b0001: 968.2 ms),
   `TRIAGE_READY`, **within 10 s = PASS**.
   - Show the **Modulation | 1D ResNet | 2D CNN | Fusion** table — populated from
     `predict_1d_only`, `predict_2d_only` and calibrated fusion probabilities.
   - Show **Symbol-rate candidates & XGBoost evidence** — ranked real candidates; note
     XGBoost's verified objective is *symbol-rate ranking*, not modulation.
   - Show **Latency — capture completion → triage** with the current session's
     measured avg/median/max. After replaying recorded A, the panel reflects the 18
     recorded-OTA bursts (6 A + 2 B + 10 C; all 18 within target). The saved R1
     artifact run includes the 4 live bursts too: **22/22 within target, avg
     1,129.36 ms, max 2,433.75 ms**. Timing reference is written in the panel.
   *Evidence for R1.3.*
7. **Three distinct real transmissions (scroll further):** show **Transmission A / B /
   C** cards with provenance, SHA-256, centre/sample rate, burst count, modulation, baud,
   CFO, SNR, mean latency, and working **REPLAY / ANALYZE / PROVENANCE** buttons; show
   the comparison table below. All three are labelled **RECORDED OTA REPLAY**, not live.
   *Evidence for R1.4's three real transmissions and R1.1 provenance.*
8. **Live RF captures (just below A/B/C):** show **LIVE RF CAPTURES — GENUINE LIVE
   RECEPTION (REMOTE KIWISDR)** with L1 14.074 MHz, L2 10.000 MHz, L3 15.000 MHz, host
   `kiwisdr.owdjim.gen.nz:8073`, IQ samples, bursts, triage, latency.
   - Click **SHOW EVIDENCE** on **L2**. The acquisition panel now shows **LIVE SDR**,
     10.0000 MHz, 87,894 IQ samples, 7.168 s, real waveform and burst regions; the green
     banner says **LIVE RF RECEPTION ESTABLISHED — 3 distinct live RF transmission(s)
     … from remote public KiwiSDR … (receive-only; NOT local RTL-SDR). Recorded A/B/C
     transmissions are replay and are NOT live RF.**
   - Say clearly: *"There is no RTL-SDR dongle attached. The 3 live RF transmissions
     were received over the internet from a public KiwiSDR network receiver on
     14.074, 10.000 and 15.000 MHz, receive-only. The A/B/C recordings are genuine
     off-air recordings replayed at original rate — labelled RECORDED OTA REPLAY. We
     never call replay live RF."*
   - Note: live triage outputs are hypotheses (UNKNOWN / low-confidence OOK) because
     the live content was not protocol-decoded and these bands are outside the
     training distribution; R2 is where accuracy is measured against ground truth.
   *Evidence for R1.4 and R1.1's live path.*
9. If asked, **R1 ARTIFACT & PROVENANCE** (bottom) shows: official live RF demonstrated
   = True, recorded OTA replay is live RF = False, RTL-SDR error, KiwiSDR probe
   reachable/iq_received = True, artifact run ID, and limitations.

**R1 verdict to state:** R1.1–R1.4 all satisfied; R1.3 max queue-inclusive latency
2.43 s vs 10 s target; R1.4 uses 3 distinct live RF captures from a remote public
KiwiSDR, explicitly disclosed; 3 recorded OTA replays are kept separate.

---

### 1:50 — R2 — Blind Recovery Benchmark

1. Click the **R2 — BLIND RECOVERY BENCHMARK** tab. The official artifact is loaded by
   default (green banner: `OFFICIAL EVIDENCE — r2-official-20261219-151329-379f45`).
2. Checklist across the top: **R2.1 VERIFIED · R2.2 VERIFIED · R2.3 VERIFIED · R2.4
   VERIFIED**.
3. **Dataset configuration:** 342 total / 324 signal / 18 OOD; 9 modulations; SNR 0–20
   dB; fixed seed 20261219; 324 unique payloads; 0 duplicates; train/eval overlap 0;
   ground truth separated; dataset hash `5298028295001bb2…`. Point out the generator
   summary: framing-aware training-matched channel model, impairments, 4096 samples @
   192 kHz, 8-byte payload, repeated `[SYNC][LEN][PAYLOAD][CRC]`.
   *Evidence for R2.1.*
4. **Model evaluation / accuracy vs SNR:** show Fusion **93.06% (201/216)**, 1D ResNet
   92.59% (200/216), 2D CNN 83.80% (181/216), Fusion Top-3 100%, overall Top-1 83.95%,
   macro-F1 85.14%. Show the **ACCURACY vs SNR** chart: 90% dashed target line, shaded
   SNR≥10 dB region, three measured curves (at 10 dB Fusion 90.74%, 12 dB 96.30%, 15 dB
   92.59%, 20 dB 92.59%). Show the **CONFUSION MATRIX** below/right, from the same blind
   predictions. Open **OPEN ACCURACY PNG** if a larger view is useful.
   *Evidence for R2.2.*
5. **Per-modulation recovery (scroll down):** show the table at SNR≥12 dB: BPSK
   100.00%, QPSK 94.44%, 8PSK 83.33%, 2-FSK 94.44%, 4-FSK 88.89%, MSK 83.33%,
   16QAM 94.44%, OOK 94.44%, 4-ASK 88.89%; overall 148/162 = 91.36%; **9/9 modulations
   meet 80% → R2.3 VERIFIED**. 8PSK and MSK are the tightest (83.33%). Point out the 80%
   line and bars, and the CRC-vs-SNR chart. State: *"The remaining 14 failures—8 CRC
   failures and 6 frame-not-found—stay in the denominator; 0 false-positive CRC passes;
   0/18 OOD captures passed CRC."* Open **OPEN PER-MOD CRC PNG** if needed.
   *Evidence for R2.3.*
6. **Top-1 vs Top-K (scroll further):** show the K=48 comparison: Top-1 **17.90%**
   (29/162) → Top-K **91.36%** (148/162), **+73.46 pp**, relative **+410.39%**; payload
   exact 17.90% → 91.36%; all-SNR 11.11% → 65.43% (+54.32 pp); 324 vs 7,029 candidates
   evaluated (avg 21.69/capture); average recovery latency 111.9 ms → 1,505.6 ms per
   capture; false positives 0 vs 0; 119 captures rescued. Show the overall and
   per-modulation comparison bars (all 9 modulations improve, 4-FSK 0.00→88.89).
   Note the graphs are generated from the same blind captures; no ground truth selects
   candidates. Top-1 and Top-K use the same receiver and search rules.
   *Evidence for R2.4.*
7. **Single-capture recovery demo (scroll down):**
   - Default case is **CASE S · cap_0001 — curated verified-success case**. Click
     **RUN BLIND ANALYSIS** (models load once, ~12–18 s). Show the blind panels:
     Fusion QPSK 61.9%; candidates 3; candidate table ranks 1–3, with rank 3 selected.
     The reference panel remains **○ HIDDEN UNTIL REVEAL**.
   - Click **REVEAL REFERENCE RESULT** (~2 s). Show: reference QPSK @ 20.0 dB, 9.60 kBd,
     CFO +1,246.9 Hz, payload `39574c4171386545`, CRC `0xB33A`; comparison QPSK→QPSK
     CORRECT, **CRC PASS**, payload EXACT MATCH, Top-1 baseline CRC FAIL, **Rescued by
     Top-K = YES — Top-K recovered the payload the Top-1 candidate missed**.
     Candidate table now supports the winner (rank 3, 9.62 kBd, CRC PASS, exact payload).
     Say: *"This is one illustrative capture, not aggregate performance; the aggregate
     is the R2.3 table."*
   - Click **LOAD DIFFICULT CASE** (CASE D, cap_0003), click **RUN BLIND ANALYSIS**,
     wait, then **REVEAL REFERENCE RESULT**. Show: reference 4-ASK @ 0.0 dB, baud
     16.00 kBd; fusion still predicts 4-ASK (78.6%), **48 candidates evaluated**, **no
     CRC-verified candidate**, Top-K winner `—`, status **PARTIAL — CRC/payload/
     classification mixed**; recovered payload is not substituted. This explains the
     remaining limitation honestly.
   *Evidence for the single-capture demo, candidate engine and blind/reveal separation.*
8. **Benchmark provenance (bottom):** show run ID, git commit, dirty flag, dataset/config
   hashes, checkpoint hashes, CUDA device, timestamp, benchmark artifacts on disk, and
   the limitations/audit line (*"Blind-integrity audit: 10/10 checks verified; audit
   status PASS"*). Open **VIEW DETAILED RESULTS** to show the per-capture table; use
   **EXPORT JSON** / **EXPORT CSV** if the mentor wants a copy. (The export dialog
   writes to `outputs/mentor_demo/ui/exports/` or a chosen path.)
   *Evidence for provenance/reproducibility.*
9. **Quick diagnostic (optional, only if asked):** **RUN QUICK DIAGNOSTIC** runs a small
   subset in a background QThread (~1.5–3 min with the new K=48/search; it is still a
   diagnostic) and is clearly marked **QUICK DIAGNOSTIC — NOT OFFICIAL EVIDENCE**; it
   never overwrites the official files. Click **LOAD
   VERIFIED RESULTS** to return to the official artifact. (Do not show the quick result
   as official; the default view is official.)

**R2 verdict to state:** R2.1 verified (324+18 captures, 9 mods, 0–20 dB, seed, fixed
hashes, independent payloads); R2.2 verified (Fusion 93.06% ≥90% at SNR≥10 dB, curve
shown); **R2.3 verified** (9/9 mods ≥80% at SNR≥12 dB; overall 91.36%; 8PSK/MSK 83.33%
are the tightest); R2.4 verified (Top-1 17.90% → Top-48 91.36%, +73.46 pp, relative
+410.39%, zero FP, 119 rescues). Residual failures remain and are shown.

---

### 4:15 — Technical Evidence (consolidated audit view)

1. Click the **TECHNICAL EVIDENCE** tab.
2. Show the consolidated table: exact 8 checks with **official requirement**, target,
   actual measured result, status, timestamp, evidence, and working **INSPECT EVIDENCE**
   buttons. Point out the official requirement text (not just titles), e.g. R2.3's
   "End-to-end frame recovery rate (CRC pass) is reported per modulation and is at least
   80% at SNR >= 12 dB." is **VERIFIED** with the per-modulation numbers and the
   remaining failure counts visible on INSPECT.
3. Click **INSPECT EVIDENCE** on **R2.3** (or any row) — it opens the real requirement
   details/evidence paths. Close it.
4. Scroll to the **Artifact tree & paths** and **Provenance / blind-integrity** section:
   - R2 audit: 10/10 checks, `0x29B1` CRC canary, corrupted-bit rejection, 0 false
     positives, 0 OOD CRC passes, 0 duplicates/overlap, fixed seed reproduction.
   - Artifact browser: preview JSON/CSV/PNG in-app or open externally; folder button.
   *Evidence for R1/R2 evidence navigation and blind integrity.*
5. **Close the loop:** state the honest overall result: **8 VERIFIED, 0 FAILED**; R2.3
   clears the per-modulation bar for all 9 modulations, but 14 of 162 SNR≥12 captures
   still fail and remain visible in the denominator and per-capture CSV.

---

## What to say if the mentor asks…

**"Is the live signal real or recorded?"**
> "Three fresh live RF transmissions were received on 14.074, 10.000 and 15.000 MHz from
> a remote public KiwiSDR over the internet — real live reception, receive-only, not a
> local RTL-SDR. Separately, the A/B/C recordings are genuine off-air Sigidwiki
> recordings replayed at their original sample rate; they are labelled RECORDED OTA
> REPLAY and are never described as live RF. There is no local RTL-SDR attached; the
> app reports that honestly."

**"How did you get R2.3 above 80% if classification is only 93%?"**
> "Classification and recovery are different. We fixed the receiver chain: 8PSK now uses
> an 8th-power CFO detector, ASK/OOK uses a 2nd-order Costas detector, FSK/MSK uses
> per-symbol instantaneous-frequency tones (no 4-FSK phase-difference alias), OOK has
> adaptive threshold variants, and the higher-order linear families get a CRC-validated
> open-loop timing search. The beam now includes 24 harmonic-expanded baud hypotheses at
> K=48. That took per-modulation CRC from 2/9 passing to 9/9 passing (overall 91.36% at
> SNR≥12 dB). It is measured on all 162 eligible captures; 8PSK and MSK are tightest at
> 83.33%, and 14 captures still fail."

**"Did Top-K help, or is it fabricated?"**
> "It's a controlled comparison on the same 324 captures, checkpoints, preprocessing,
> receiver search and CRC rules. Top-1 evaluates only candidate #1; Top-48 evaluates
> ranked candidates and selects by CRC/payload evidence only. At SNR≥12 dB it goes
> 29/162 to 148/162, +73.46 pp, relative +410.39%; no false positives; 119 captures
> rescued by the beam. The same capture cap_0001 demonstrates a rank-3 rescue;
> cap_0003 shows where the beam still fails."

**"Are the benchmarks old/training results?"**
> "No. The official run uses a fresh fixed-seed dataset generated for this run
> (`20261219`, independent payloads, 324 captures, separate ground truth), current
> checkpoint SHA-256 hashes recorded in the artifact, and an independent evaluator.
> The older `outputs/r2_benchmark/*` and `r2_full_recovery/*` runs used different
> generators/classes and are not reused as these results. The training-split metrics
> in the checkpoint metadata are not used as blind accuracy."

**"Did you hide failed captures?"**
> "No. All 216 SNR≥10 dB captures are in the classification denominator and all 162
> SNR≥12 dB captures are in the CRC denominator. Failed sync/frame-not-found captures
> remain; 0 false positives and 0/18 OOD CRC passes. The raw per-capture CSV is in
> `outputs/mentor_demo/r2_captures_official.csv`."

**"What is the candidate engine doing?"**
> "It generates blind modulation × baud hypotheses from the blind fusion and symbol-rate
> estimators, then evaluates each through ASTRA's synchronization → demodulation →
> frame search → CRC-16 validation; the table records sync, demod, CRC, payload,
> selected/rejection reason and per-candidate latency. A candidate is only shown as
> winning when its recovered bits yield a CRC-16 pass. The difficult case lists 48
> evaluated candidates and no winner."

**"What remains?"**
> "R2.3 now passes 9/9, but 14 of 162 SNR≥12 captures still fail (8 CRC failures,
> 6 frame-not-found); 8PSK and MSK are closest to the 80% line at 83.33%. Remaining work
> is to push those margins, tune fusion at 0–5 dB, and optionally add a local RTL-SDR
> path. The wider registry's untrained classes (DQPSK, 16PSK, 32QAM, 64QAM, 256QAM,
> 8-ASK) can be added after training. The K=48 beam/search costs 1.5 s/capture at
> SNR≥12 and the run takes about 11 minutes. All current limitations are in
> `RESULTS_SUMMARY.md`."

---

## Timing / UX notes

- First R1 replay: ~15 s one-time model load + ~7 s real replay; subsequent replays
  reuse the cached engine (model initialization once, per the requirement).
- R2 single-capture blind analysis: ~12–18 s; reveal: ~2 s. Both run in a QThread and
  the UI remains responsive.
- R2 official benchmark at review time: already completed
  (`r2-official-20261219-151329-379f45`, 658.8 s / about 11 min); do **not** rerun the
  full benchmark during the review unless asked. The UI **RUN BENCHMARK** button runs
  the same official runner in a background worker (~11 min with the new receiver search
  and K=48) and preserves the artifact.
- **Quick diagnostic** is the only thing to run if a smoke check is requested; it is
  clearly marked **NOT OFFICIAL** and does not overwrite official evidence.
- Real-display screenshots used in rehearsal are in `outputs/mentor_demo/ui/`:
  `desktop_start_script.png` (mentor workspace as rendered on the laptop display;
  one-command launch verified by window title), `desktop_workstation.png` (normal
  workstation with the cyan **PHASE 2 — MENTOR DEMO** entry),
  `desktop_from_workstation_button.png` (workspace opened from that button),
  `final_*.png` (tabs), `demo_reveal.png`, `demo_difficult_reveal.png`,
  `final_r2_*.png`, `final_evidence_000.png`.
- Outputs / evidence are never deleted by the UI. `REFRESH EVIDENCE` re-reads
  `outputs/mentor_demo/requirements.json`, `r1_measurements.json`,
  `r2_benchmark_official.json`.
