# ASTRA — Modulation Taxonomy Audit
**Audit Date:** 2026-12-17

---

## 1. Authoritative Comparison Table (8 vs. 10/11 vs. 14 vs. 16 Classes)

| Dataset / Model / Config | Class Count | Exact Class Names | Label Mapping / Aliases | Checkpoint Compatibility |
| :--- | ---: | :--- | :--- | :--- |
| **CSPB.ML.2018R2 / Starter (`classes.json`, `cspb_baseline_report.json`)** | 8 | `bpsk, qpsk, 8psk, dqpsk, msk, 16qam, 64qam, 256qam` | Lowercase strings | Legacy v1 (`ASTRA_Modulation_Model_Starter/*.pt`); **incompatible** with 16-class V2/V3 checkpoints |
| **Legacy V2 Synthetic (`ASTRA_MODULATION_SYNTHETIC_V2`, `configs/models.yaml` pre-fix)** | 10 | `2-FSK, 4-FSK, BPSK, QPSK, 8PSK, DQPSK, MSK, 16QAM, 64QAM, 256QAM` | `astra_config/classes.py` (pre-fix) | Incompatible with 16-class checkpoints |
| **V2 Benchmark & Dataset (`ASTRA_MODULATION_DATASET_V2`, `ASTRA_FINAL_TEST_SET_V2_BLIND`)** | 11 | 10 above + `UNKNOWN` (or `NOISE` in older `model_manifest.json`) | `UNKNOWN` / `NOISE` mapped identically | Incompatible with 16-class checkpoints without slicing |
| **`full_verification_suite/ground_truth.csv`** | 14 | `16PSK, 16QAM, 2FSK, 32QAM, 4ASK, 4FSK, 64QAM, 8ASK, 8PSK, BPSK, GMSK, OOK, OQPSK, QPSK` | No hyphens (`2FSK`, `4ASK`); `GMSK`/`OQPSK` aliased to `MSK` in `class_schema.py` | Missing `DQPSK` and `UNKNOWN` |
| **Current Active V2/V3 Schema (`astra_config/classes.py`, `astra_modulation_v2/class_schema.py`, `models/model_manifest.json`, `fusion_config.yaml`)** | **16** | `2-FSK, 4-FSK, BPSK, QPSK, 8PSK, 16PSK, DQPSK, MSK, 16QAM, 32QAM, 64QAM, 256QAM, 4-ASK, 8-ASK, OOK, UNKNOWN` | `normalize_modulation_name()` normalizes hyphens, underscores, `gmsk`/`oqpsk` $\rightarrow$ `MSK`, `noise`/`awgn`/`cw`/`chirp` $\rightarrow$ `UNKNOWN` | **Matches** `checkpoints/astra_resnet1d_v2.pt` `(16, 256)`, `checkpoints/astra_spectrogram_cnn_v2.pt` `(16, 256)`, and `checkpoints/astra_learned_fusion.pt` `(16, 128)` |

---

## 2. Identified Conflicts & Risks

1. **Stale Docstrings in `astra_modulation_v2/class_schema.py`:** Lines 4–15, 133, and 139 still state *"Exactly 11 Classes"* / `"[0..10]"` even though `NUM_CLASSES_V2 = 16` and `MODULATION_CLASSES_V2` has 16 entries.
2. **GMSK & OQPSK Aliasing Risk:** `_CLASS_ALIASES` in `astra_modulation_v2/class_schema.py` and `astra_config/classes.py` maps both `"oqpsk"` and `"gmsk"` to `"MSK"`. While GMSK is closely related to MSK, **OQPSK is a PSK scheme** (half-symbol Q-channel offset QPSK) — aliasing `OQPSK` to `MSK` causes Stage 6/7 to route OQPSK through the FSK discriminator instead of linear PSK synchronization.
3. **Evaluation Script vs. Checkpoint Mismatch:** Scripts targeting 11-class `ASTRA_FINAL_TEST_SET_V2_BLIND` (`scripts/evaluate_v2_fusion.py`, `scripts/run_blind_benchmark_v2.py`) load the 16-class checkpoints (`astra_resnet1d_v2.pt`), meaning 5 classes (`16PSK`, `32QAM`, `4-ASK`, `8-ASK`, `OOK`) have non-zero logits even when evaluating an 11-class dataset.
4. **Training Volume Imbalance Across Taxonomies:** `ASTRA_MODULATION_DATASET_V2` has 7,660 captures across 11 classes, whereas `ASTRA_MODULATION_V3_AUGMENTED` has only 2,400 captures (150/class) across 16 classes.

---

## 3. Recommended Canonical Taxonomy (No Changes Applied Yet)
- Keep the **16-class canonical schema** (`2-FSK, 4-FSK, BPSK, QPSK, 8PSK, 16PSK, DQPSK, MSK, 16QAM, 32QAM, 64QAM, 256QAM, 4-ASK, 8-ASK, OOK, UNKNOWN`) as the single authoritative taxonomy across all configs, manifests, and checkpoints.
- **Future refinement (separate PR):** Stop aliasing `OQPSK` to `MSK` (either add `OQPSK` as a 17th class or alias `OQPSK` to `QPSK` for linear PSK routing), and clean up stale `11-class` docstrings in `astra_modulation_v2/class_schema.py`.
