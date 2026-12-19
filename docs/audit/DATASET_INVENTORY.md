# ASTRA — Dataset Inventory Audit
**Audit Date:** 2026-12-17  
**Total Local Dataset Footprint (`datasets/`):** 33,966 files (~3.05 GB across 12 directories)

---

## 1. Local Datasets Inventory (`datasets/`, `test_signals/`, `full_verification_suite/`)

| Dataset / Folder | Files | Size | Formats | Classes / Coverage | Metadata & Ground Truth | Limitations |
| :--- | ---: | ---: | :--- | :--- | :--- | :--- |
| `datasets/astra_synthetic_enriched_v2` | 10,012 | 148.75 MB | `.iq` (1,333), `.wav` (667), `.json` (8,004), `.csv` (8) | Multi-modulation synthetic captures | `dataset_metadata.json` + per-capture `.capture.json` & `.truth.json` | 2,000 captures total; check class balance before full-chain training |
| `datasets/ASTRA_MODULATION_DATASET_V2` | 7,667 | 1,465.65 MB | `.iq` (7,660), `.csv` (5), `.json` (2) | 11 classes (`2-FSK..256QAM, UNKNOWN`) | `train.csv` (4,900), `validation.csv` (1,050), `test.csv` (1,050), `ood_test.csv` (660) | Missing 5 V3 classes (`16PSK`, `32QAM`, `4-ASK`, `8-ASK`, `OOK`); modulation-level GT only (no FEC/payload bits) |
| `datasets/ASTRA_MODULATION_SYNTHETIC_V2` | 5,976 | 748.69 MB | `.iq` (5,970), `.csv` (5), `.json` (1) | 10 classes (no `UNKNOWN`) | `all.csv`, `train.csv`, `val.csv`, `test.csv`, `ood.csv` | No `UNKNOWN` rejection class; no downstream bit/FEC GT |
| `datasets/astra_fsk_enriched_v1` | 3,012 | 53.43 MB | `.iq` (600), `.json` (2,404), `.csv` (8) | FSK-focused synthetic captures | Per-capture `.capture.json` & `.truth.json` | Narrow modulation scope (FSK only) |
| `datasets/ASTRA_MODULATION_V3_AUGMENTED` | 2,401 | 301.09 MB | `.iq` (2,400), `.json` (1) | **16 classes** (150/class, balanced) | `manifest.json` (`train`: 1,920, `val`: 480) with SNR, CFO, rolloff, multipath, `source_id` | Only 150 captures/class; modulation/baud/channel GT only (no FEC/frame/payload GT) |
| `datasets/astra_training_dataset` | 1,652 | 23.04 MB | `.iq` (200), `.wav` (80), `.sigmf-data/.meta` (40+40), `.json` (1,284), `.csv` (8) | Multi-format synthetic captures | Per-capture `.capture.json` & `.truth.json` | Small (320 captures) |
| `datasets/ASTRA_FINAL_TEST_SET_V2_BLIND` | 1,101 | 137.95 MB | `.iq` (1,100), `.json` (1) | 11 classes (100/class) | `blind_benchmark_manifest.json` | Missing 5 new V3 classes; modulation/channel GT only |
| `datasets/ASTRA_FINAL_TEST_SET` | 1,053 | 154.61 MB | `.npy` (1,050), `.json` (2), `.csv` (1) | 10 modulations + 50 noise (`1,000 + 50`) | `ground_truth.json` with full `payload_bits`, `frame_bits`, `modulated_bits`, `fec_family`, `interleaver_family`, `cfo_hz`, `snr_db` | Missing 5 new V3 classes (`16PSK`, `32QAM`, `4-ASK`, `8-ASK`, `OOK`) |
| `datasets/astra_synthetic_v1` | 524 | 6.46 MB | `.iq` (64), `.wav` (24), `.sigmf` (12), `.json` (404), `.csv` (8) | Multi-format V1 synthetic | Per-capture `.capture.json` & `.truth.json` | Small (100 captures) |
| `datasets/test_100_signals` | 524 | 6.46 MB | `.iq` (64), `.wav` (24), `.sigmf` (12), `.json` (404), `.csv` (8) | Identical structure to `astra_synthetic_v1` | Per-capture `.capture.json` & `.truth.json` | Likely duplicate/mirror of `astra_synthetic_v1` |
| `datasets/blind_test` & `evaluation_truth` | 44 | 0.70 MB | `.iq` (10), `.wav` (2), `.sigmf` (2), `.json` (28), `.csv` (2) | 14 blind test captures | `blind_test/` (capture metadata) + `evaluation_truth/` (`.truth.json`) | Very small (14 captures) |
| `full_verification_suite/` | 141 | 16.03 MB | `.iq` (70), `.wav` (70), `.csv` (1) | 14 classes (`16PSK, 16QAM, 2FSK, 32QAM, 4ASK, 4FSK, 64QAM, 8ASK, 8PSK, BPSK, GMSK, OOK, OQPSK, QPSK`) | `ground_truth.csv` | No `DQPSK` or `UNKNOWN`; `GMSK`/`OQPSK` aliased to `MSK` |
| `test_signals/` | 52 | 3.36 MB | `.iq`, `.wav`, `.sigmf-data/.meta`, `.json` | 15 demonstration signals | `MANIFEST.json` + `.capture.json` + `.truth.json` | Small demo/smoke suite only |

---

## 2. Specific Dataset Audits (A, B, C, D)

### Dataset A — CSPB.ML.2018R2
- **Expected:** 28 downloaded batches covering 8 classes (`BPSK`, `QPSK`, `8PSK`, `DQPSK`, `MSK`, `16-QAM`, `64-QAM`, `256-QAM`).
- **Actual State on Disk:** **The 28 raw CSPB batches are NOT present in this workspace.**
  - Only extracted subset files (`cspb_*.iq`) exist inside `datasets/ASTRA_MODULATION_DATASET_V2/captures/` (mixed with synthetic captures), alongside historical evaluation artifacts in `ASTRA_Modulation_Model_Starter/ASTRA_Modulation_Model_Starter/` (`src/cspb_loader.py`, `src/train_cspb.py`, `eval_results/cspb_baseline_report.json`).
  - `legacy_modulation_v1` references to `outputs/CSPB.ML.2018R2/best_model.pt` do not exist.

### Dataset B — TorchSig
- **Installed Status:** **`torchsig` is NOT installed** in `.venv` (`importlib.util.find_spec("torchsig") is False`).
- **Capabilities (via official TorchSig documentation):** Supports 60+ signal/modulation classes (ASK, FSK, PSK, QAM up to 1024-QAM, PAM, OFDM, AM/FM/PM, plus Wi-Fi/BLE/LoRa/Zigbee/LTE) and composable channel impairments (`AddNoise`, `FrequencyOffset`, `PhaseNoise`, `RandomDelay`, fading, nonlinear compression).
- **Suitability:** High value as an **external augmentation/generalization source** for OFDM, higher-order QAM, and realistic fading, **provided** it is mapped strictly to ASTRA's canonical class schema without overwriting `astra_synthetic`'s full-chain bit/FEC/payload ground truth.

### Dataset C — ASTRA Synthetic Transmission-Chain Data (`astra_synthetic/`)
All **8 required engines** exist, are modularized, and have 48 unit tests in `astra_synthetic/tests/`:
1. **Payload Engine (`astra_synthetic/payload/`):** Generates ASCII/binary/structured payloads with validators.
2. **Frame Engine (`astra_synthetic/framing/`):** Generates sync words, headers, CRC-8/16/32, and frame boundaries.
3. **FEC Engine (`astra_synthetic/fec/`):** Supports Convolutional, Reed-Solomon, Concatenated, and LDPC encoding + padding/profiles.
4. **Interleaver Engine (`astra_synthetic/interleaving/`):** Block, Convolutional, Diagonal, and Pseudo-Random permutations.
5. **Modulation Engine (`astra_synthetic/modulation/`):** FSK, PSK, QAM bit-mapping, RRC pulse shaping, and normalization.
6. **Channel Impairment Engine (`astra_synthetic/channel/`):** AWGN, CFO, clock offset, drift, fading, gain, interference, multipath, phase, timing.
7. **IQ/WAV Capture Engine (`astra_synthetic/capture/`):** Serializes `.iq` (raw float32), `.wav` (int16/float32 with quantization scale), and `.sigmf-data/.sigmf-meta`.
8. **Ground-Truth Orchestrator (`astra_synthetic/orchestration/`):** Coordinates `seed_manager.py`, `chain_ids.py`, `splits.py`, `truth_builder.py`, `visible_metadata.py`, and `manifests.py`—producing separated `.capture.json` (blind-safe visible metadata) and `.truth.json` (full chain lineage).

### Dataset D — External Real-World Validation Datasets (Literature / Format Audit)
| Dataset | Signal Coverage | Format & Labels | License | Suitability for ASTRA |
| :--- | :--- | :--- | :--- | :--- |
| **LoRaIQ** | Real-world EPFL rooftop/UAV LoRa frames (CSS/LoRa PHY, Spreading Factors) | SigMF (`.sigmf-data` + `.sigmf-meta`) + `dataset.csv` | **CC BY 4.0** | **Protocol-specific (LoRa CSS)** — useful as an `UNKNOWN`/out-of-distribution rejection test or future LoRa decoder, **not** general PSK/QAM/FSK modulation validation. |
| **Panoradio HF** | 18 shortwave HF modes (Morse/OOK, PSK31/63, QPSK31, RTTY FSK, Olivia MFSK, DominoEx, MT63, Navtex, USB/LSB, AM, Radiofax) | 172,800 vectors $\times$ 2,048 complex IQ @ $f_s = 6\text{ kHz}$ | Open research/educational (Panoradio SDR) | **Protocol/HF-mode specific** with realistic Watterson ionospheric fading — good for narrowband HF/FSK/PSK robustness testing. |
| **RadioPile** | ~117 GB unified multi-task collection (Wi-Fi, ITS-band, satellite feeds, CAMRAS, etc.) | Standardized windowed IQ (`.npz` / HDF5) + SigMF metadata | **Mixed** (CC BY 4.0 & CC BY-NC-SA 4.0 depending on slice) | **General + multi-standard RF** — best external source for real-world OTA satellite/terrestrial captures; filter slices by license & modulation overlap before use. |
