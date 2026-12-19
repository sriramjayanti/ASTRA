# ASTRA — Multi-Hypothesis Candidate Engine Architecture

**Principle:** Avoid single-shot brittle classification while preventing combinatorial explosion under a `<30s` CPU budget.

---

## 1. Candidate Data Contract (`CandidateRecord`)

Every hypothesis flowing from Stage 5 through Path B carries:
- `candidate_id`, `analysis_id`, `burst_id`
- `modulation_hypothesis` (canonical registry name), `symbol_rate_hypothesis` (Hz)
- `initial_confidence` (fused mod prior $\times$ baud score), `signal_quality` (RF quality & SNR)
- `synchronization_metrics` (`locked`, `cfo_hz`, `evm_percent`, `sync_score`)
- `demodulation_metrics` (`bit_count`, `mean_abs_llr`, `phase_variant_id`)
- `recovery_status` (`PENDING`, `VALIDATED`, `UNVERIFIED`, `REJECTED`, `FAILED`)
- `validation_status` (`crc_passed`, `sync_found`, `syndrome_score`)
- `evidence` (dict of per-stage diagnostics)
- `rejection_reason` (human-readable reason populated for R3 Analyst Report)
- `final_ranking_score`

---

## 2. Generation, Pruning & Adaptive Beam Control

1. **Generation**: Cross-product of Top-$M$ modulation hypotheses ($M \le 3$) and Top-$B$ baud hypotheses ($B \le 3$), plus harmonic checks ($R_s/2, 2R_s$) when baud confidence $< 0.5$.
2. **Physical Pruning**:
   - Reject any pair where samples-per-symbol $\text{SPS} = f_s / R_s < 1.4$ or occupied bandwidth exceeds $1.25 f_s$.
   - Deduplicate `(modulation, round(baud, -1))` pairs keeping highest prior score.
3. **Adaptive Computational Budget**:
   - **Clean burst** ($\widehat{\text{SNR}} \ge 12\text{ dB}$, mod conf $\ge 0.75$, RF clean): `beam_width = 1` (fast Path B, $<0.5\text{s}$).
   - **Borderline / degraded burst**: `beam_width = 3` (max 5 trajectories).
   - **Early Stopping**: Stop remaining Path B candidates immediately when `crc_passed == True` AND `overall_sync_score >= 0.70`.

---

## 3. Evidence-Based Candidate Ranking

- **Primary Scorer:** Existing 105-feature XGBoost `PipelineScoringEngine` (`checkpoints/pipeline_scorer_xgb/xgboost_model.json` + `calibrator.joblib`), which already runs in `astra_cli/analyze.py`.
- **Transparent Fallback (when scorer unavailable or fails):** Lexicographic/gated ranking:
  1. `crc_passed == True` outranks all non-CRC paths.
  2. Next, sort by `(validation_confidence, sync_score, -evm_percent, initial_confidence)`—explicitly marked `SCORER_FALLBACK` in telemetry rather than inventing unvalidated linear weights.
- **Rejection Logging (R3):** Every non-winning candidate records its exact `rejection_reason` (e.g., `"Pruned: SPS=1.12 < 1.4"`, `"Sync EVM=48.2% > threshold"`, `"CRC-16 mismatch"`).
