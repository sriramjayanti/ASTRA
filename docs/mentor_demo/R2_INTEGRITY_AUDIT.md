# R2 Blind Integrity & Reproducibility Audit

**Scope:** ASTRA Mentor Demo — R2 blind recovery benchmark (`phase2/mentor_demo/r2_benchmark.py`,
`scripts/run_mentor_r2_benchmark.py`).
**Machine-readable companion:** `outputs/mentor_demo/r2_benchmark_official.json` →
`technical_evidence.blind_integrity` (alias `blind_integrity`).
**Requirements mapping (locked with lead / `requirements.json`):**
R2.1 = dataset; R2.2 = classification accuracy; R2.3 = end-to-end CRC recovery;
R2.4 = Top-1 vs Top-K comparison. Blind integrity and reproducibility are **not**
R2.4; they are reported here and under `technical_evidence` / `provenance`.

---

## 1. Zero-oracle blind contract

Only the following are passed to inference / recovery:

- IQ samples (complex64), sample rate (Hz), anonymous capture id (`cap_XXXX` / `ood_XXXX`);
- blind candidate modulation (from deployed Fusion probabilities restricted to the
  deployment's trained/eligible signal classes) and blind candidate symbol rate
  (from `SymbolRateEstimator` and the generic transition-rate estimator);
- window indices for the 3-window averaged classifier.

Never passed to inference or recovery:

- ground-truth modulation, true symbol rate / SPS, SNR label;
- reference payload bytes/hex, reference CRC value;
- answer-bearing filenames or manifest fields.

Ground truth lives in a separate file (`benchmark_dataset/ground_truth.json`); the
blind manifest (`benchmark_dataset/blind_manifest.json`) contains only
`capture_id, path, sample_rate_hz, n_samples, iq_dtype, sha256`. Capture ids are
assigned after a deterministic permutation, so id/filename do not encode
modulation or SNR.

### Function-level separation

`classify_capture`, `transition_baud_candidates`, `build_blind_candidate_beam`,
`evaluate_candidate`, `blind_analyze_capture` have no ground-truth parameter and
are AST-audited for forbidden identifiers (`gt`, `ground_truth`, `truth`,
`SPS_LIST`, `true_modulation`, `true_baud`, ...). GT is first read in
`_score_capture` / `_score_ood` / demo evidence assembly, strictly after blind
analysis completes.

## 2. Audit checks (implemented in code and re-run on every benchmark run)

| ID | Check | Method |
|----|-------|--------|
| BI-01 | No answer-bearing filenames/metadata | blind manifest key allow-list; filename/id regex; no mod/SNR/payload tokens in names |
| BI-02 | Blind functions accept no GT and use no generator constants | AST inspection of the 5 blind functions + signatures |
| BI-03 | No GT modulation injection | candidate modulations ⊆ trained/eligible set; candidate #1 = top allowed blind Fusion class; verified against fusion Top-5 |
| BI-04 | No truth-baud fallback | every evaluated baud's `baud_source` ∈ {`symbol_rate_xgb`, `transition_rate_*`}; no hardcoded baud/SPS in blind path |
| BI-05 | No transmitted-bit/payload substitution; CRC from recovered bits | CRC-16-CCITT known vector `"123456789"` → `0x29B1`; valid frame passes; corrupted payload bit rejected; recovered payload only from `scan_crc16_frames`; payload-exact never true without CRC pass |
| BI-06 | Absent FEC/interleaving never counted as success | no FEC/interleaver tokens/usage in blind path; CRC passes = payload-exact + payload-mismatch false positives |
| BI-07 | Accidental validations disclosed | CRC pass with mismatching payload and any OOD CRC pass are counted as false-positive validations and never as exact success |
| BI-08 | Independent captures/payloads; no duplicates; eval ≠ train | unique payloads = captures; duplicate hash count = 0; SHA-256 comparison vs all existing `.npy` under `datasets/`, `test_signals/`, `full_verification_suite/`; eval seed 20261219 vs training seed 42 |
| BI-09 | Reproducible generation | regenerate 3 signal captures from separated GT seed parts; SHA-256 must match persisted captures |
| BI-10 | OOD handling disclosed | OOD captures excluded from accuracy/CRC denominators and reported separately |

Audit status is `PASS` only when every check passes; `forbidden_signals_found`
is empty on a clean run.

## 3. Findings and fixes applied

### 3.1 Legacy artefacts are not reused

- `outputs/r2_benchmark/` (historical): used non-training modulations (e.g. 64QAM),
  fixed SPS=8 / 24 kBd, a **CRC proxy** (sync lock + modulation match + baud within
  5%) instead of real CRC, and a GT-payload substring search
  (`_check_crc_match_in_bits`) that searched recovered bits for the reference
  payload and validated with the reference CRC. Its "CRC pass" numbers were not
  blind CRC evidence.
- `outputs/r2_full_recovery/` (historical): 64QAM (untrained), fixed SPS=8,
  one baud candidate only, non training-matched generator; real CRC was very low.
- `checkpoints/fusion_calibration.json` claims `test_top1_snr_ge_10db = 89.73` on a
  Kaggle test split. That is a training-script split claim, **not** independent
  evidence; it is recorded in provenance but never reported as an R2 result.

### 3.2 Symbol-rate Top-K candidate bugs

- Old `scripts/run_r2_benchmark.py` read `sr_pred.top_candidates` (does not exist;
  the field is `top_k`, entries use `rate_hz` / `score`) → SR Top-K was never
  evaluated; only the best baud was used.
- `phase2/triage/rapid_triage.py` had a matching key mismatch (`symbol_rate_hz` /
  `probability` vs `rate_hz` / `score`); fixed by the lead. R2 does not edit that
  file and reads the real `top_k`/`rate_hz`/`score`/`samples_per_symbol` fields
  directly.

### 3.3 Candidate beam wastes/coverage bugs (found during quick diagnostic)

- Candidate modulations originally allowed all registry L5 classes, including six
  the current checkpoints were never trained on (16PSK, DQPSK, 32QAM, 64QAM,
  256QAM, 8-ASK). Quick traces showed e.g. OOK spending 7/12 candidates on
  untrained classes. **Fix:** candidate modulations are restricted to the
  deployment's trained/eligible set (checkpoint `locked_classes` ∩ registry L5 =
  the 9 benchmark modulations). This is model-capability metadata, not per-capture
  GT; documented in the artifact and BI-03.
- The first baud pool interleaved transition candidates at every other rank,
  pushing `SymbolRateEstimator` ranks 4–5 out of the Top-6 bauds, and pair ordering
  under-covered bauds for the top modulation. Quick traces showed 16QAM true
  8000 Hz was SR rank 4 and never reached; 8PSK true 19200 Hz was SR rank 4.
  **Fix (current run):** pool = SR/transition base candidates + generic harmonic/
  sub-harmonic/fractional derivatives (×0.5, ×2, ×1/3, ×3, ×0.75, ×4/3, ×2/3, ×1.5,
  ×0.25, ×4, ×0.8, ×1.25), deduped within 0.5%; up to 24 baud candidates; pairs ordered
  by `priority = baud_rank + 2*(mod_rank-1)` with K=48 (Top-1 mod covers bauds 1–24,
  Top-2 1–22, Top-3 1–20, Top-4 1–18).

### 3.4 Other confirmed bugs / limitations

- Sync/baud tolerance is ~±0.5% (1% baud error fails); recovery still depends on blind
  baud estimation accuracy. Harmonic-expanded beam candidates and CRC-validated timing/
  CFO search improved recovery; remaining failures stay in the denominator.
- **Resolved during the recovery fix:** FSK/MSK now use per-symbol instantaneous-
  frequency tones (avoiding the 4-FSK symbol-spaced phase alias); ASK/OOK use a
  2nd-order Costas detector; 8PSK uses an 8th-power CFO detector and alternate CFO
  hypotheses; OOK has adaptive threshold variants; linear families use a bounded
  CRC-validated open-loop timing search. Current result: 9/9 modulations pass R2.3 at
  SNR≥12 dB (148/162 = 91.36%); 8 CRC failures + 6 frame-not-found remain visible.
- `checkpoints/pipeline_scorer_xgb` is a directory; checkpoint hashing handles
  directories deterministically (hash of contained files) instead of failing.

## 4. Recovery-path integrity

`evaluate_candidate` executes:

1. `SynchronizationEngine.synchronize(iq, {modulation, symbol_rate_hz, sample_rate_hz})`
2. `DemodulationEngine.demodulate({modulation, symbol_samples, sample_rate_hz, symbol_rate_hz})`
   and its rotational/tone-swap phase-ambiguity variants;
3. `phase2.receiver.recovery_pipeline.scan_crc16_frames(hard_bits)` — scans for
   `0x1ACFFC1D` (Hamming ≤ 2), reads LEN, extracts payload, computes
   CRC-16-CCITT (poly `0x1021`, init `0xFFFF`, no reflection, xorout 0) over
   `LEN||PAYLOAD` from the **recovered** bits and compares with the recovered CRC.

No FEC, interleaving, or transmitted-bit substitution is applied. A winner is
selected by the first CRC-16 pass in candidate rank order (evidence only); the
reference payload is used only post-hoc to decide payload-exact vs accidental
false-positive validation. All captures stay in the denominator regardless of CRC
failure or frame-not-found.

## 5. Dataset integrity & reproducibility

- 324 signal captures (9 modulations × 6 SNRs × 6 per cell) + 18 OOD captures
  (noise / two-tone CW / chirp from the UNKNOWN training distribution), persisted
  as anonymous `.npy` files; ground truth separated.
- Fixed eval seed `20261219`; per-capture RNG streams derived from
  `[seed, 3000, mod_idx, snr_idx, j]`; independent payload streams from
  `[seed, 7000, mod_idx, snr_idx, j, retry]`; 324 unique payloads; 0 duplicates.
- Training corpus is not bundled; disjointness is evidenced by disjoint seeds,
  independent RNG streams, framing-aware generator (not training windows), and
  SHA-256 comparison against every existing `.npy` in the repository datasets
  (0 overlaps).
- Dataset hash = SHA-256 over sorted capture hashes; config hash = SHA-256 over
  canonical config; checkpoint SHA-256 recorded; git commit + working-tree status,
  environment and hardware recorded in provenance.
- Captures are deterministic and regenerable from recorded seed parts (BI-09).

## 6. Honest-failure policy

Targets are evaluated strictly: R2.2 PASS only if Fusion Top-1 at SNR≥10 dB is
≥90%; R2.3 PASS only if **every** selected modulation reaches ≥80% CRC at
SNR≥12 dB (all eligible captures in denominator); R2.4 status is PASS for a
positive measured Top-K CRC improvement with real evidence and no false-positive
increase, PARTIAL for zero improvement (or improvement with FP increase), FAIL for
regression. Raw measured rates are always reported regardless of status. If FSK/OOK
or dense-mod receiver limitations keep some modulations at 0%, those modulations
remain in the denominator and the requirement is FAIL.
