# ASTRA Phase 2 — Multi-Hypothesis Candidate & Adaptive Experiment Engine

## Implementation
- **`phase2/experiments/manager.py` (`AdaptiveExperimentManager`):**
  - Generates `(modulation, symbol_rate)` hypotheses dynamically from `SignalProfile`.
  - Prunes invalid candidates (`SPS = fs / baud < 1.4`, `UNKNOWN`/OOD).
  - Deduplicates `(modulation, round(baud, -1), strategy)`.
  - Dynamically injects `rl_sync_fallback` on dense PSK/QAM failures (`evm > 35%` or sync miss) and `harmonic_half`/`harmonic_double` probes when baud confidence `< 0.50`.
  - Early-stops on verified `crc_passed == True` + `sync_score >= 0.70`, and enforces `time_budget_ms` and `max_experiments`.
  - Logs explicit `rejection_reason` for every rejected/pruned hypothesis into `EvidenceGraph`.
