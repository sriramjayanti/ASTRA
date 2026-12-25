# ASTRA — Training & Datasets (`HWA26-WM33`)

Back to [`README.md`](../../README.md) · Results: [`../../RESULTS.md`](../../RESULTS.md)

## 1. Taxonomy Note (Schema vs. Locked-10 Fine-Tuning)
- **Canonical schema (`astra_modulation_v2/class_schema.py`):** `16` classes (`2-FSK`, `4-FSK`, `BPSK`, `QPSK`, `8PSK`, `16PSK`, `DQPSK`, `MSK`, `16QAM`, `32QAM`, `64QAM`, `256QAM`, `4-ASK`, `8-ASK`, `OOK`, `UNKNOWN`).
- **Latest checkpoint fine-tuning (`locked_classes`):** `10` locked classes (`BPSK`, `QPSK`, `8PSK`, `2-FSK`, `4-FSK`, `MSK`, `16QAM`, `OOK`, `4-ASK`, `UNKNOWN`) using `CSPB.ML.2018R2 + Locked10 Synthetic`.

## 2. Benchmark Separation & Reproducibility
- **R2 official dataset (`outputs/mentor_demo/r2_benchmark_official.json`):** `324` impaired captures + `18` OOD captures, seed `20261219`, SHA-256 `5298028295001bb25e2fafbbe469fdec55c3445351a9325be0b60df3a621b0aa`.
- Ground truth is stored in a **separate file** and never passed into blind inference.
- `324` unique payloads, `0` duplicates, `0` overlap with training sets.
