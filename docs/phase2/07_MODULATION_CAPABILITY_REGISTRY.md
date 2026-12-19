# ASTRA — Modulation-Agnostic Capability Registry

**Principle:** Never restrict ASTRA to a hardcoded modulation list, never equate classifier output count with recovery capability, and handle `UNKNOWN`/unsupported/OOD signals explicitly.

---

## 1. Seven-Level Capability Classification Standard

- **LEVEL 1** — Signal generation supported (`astra_synthetic/modulation`)
- **LEVEL 2** — AI classification supported (`ResNet1DV2` / `SpectrogramCNN2DV2` / `LearnedFusionMLP`)
- **LEVEL 3** — Parameter estimation supported (`SymbolRateEstimator`, CFO, SNR)
- **LEVEL 4** — Synchronization supported (`SynchronizationEngine` carrier/timing/phase)
- **LEVEL 5** — Demodulation supported (`DemodulationEngine` hard bits)
- **LEVEL 6** — Soft-bit / LLR & channel decoding supported (LLRs -> Interleaver -> FEC)
- **LEVEL 7** — Validated end-to-end CRC & payload recovery demonstrated

---

## 2. Discovered Modulation Capability Matrix (Current State)

| Canonical Name | Family | Order ($M$) | Bits/Sym | L1 (Gen) | L2 (Cls) | L3 (Est) | L4 (Sync) | L5 (Demod) | L6 (LLR/FEC) | L7 (Blind CRC Verified) | Benchmark Eligible & Known Limitations |
|---|---|---:|---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|---|
| `BPSK` | PSK | 2 | 1 | Yes | Yes | Yes | Yes | Yes | Yes | Pending R2 | Eligible; `bpsk_rrc` |
| `QPSK` | PSK | 4 | 2 | Yes | Yes | Yes | Yes | Yes | Yes | Pending R2 | Eligible; `qpsk_rrc`; 4-way phase ambiguity |
| `8PSK` | PSK | 8 | 3 | Yes | Yes | Yes | Yes | Yes | Yes | Pending R2 | Eligible; `8psk_rrc` |
| `16PSK` | PSK | 16 | 4 | **No** | Yes | Yes | Partial | Yes | Yes | No | Missing `astra_synthetic` profile |
| `DQPSK` | PSK | 4 | 2 | Yes | Yes | Yes | Yes | Yes | Partial | Pending R2 | Eligible; `dqpsk_rrc`; differential bit mapping |
| `OQPSK` *(aliased)* | PSK | 4 | 2 | **No** | Aliased->MSK | Yes | **Defective** | **Defective** | No | No | Currently misaliased to `MSK` (FSK); needs linear Q-offset sync |
| `MSK` | CPM/FSK | 2 | 1 | Yes | Yes | Yes | Yes | Yes | Yes | Pending R2 | Eligible; `msk_cp` |
| `GMSK` *(aliased)* | CPM/FSK | 2 | 1 | **No** | Aliased->MSK | Yes | Partial | Partial | No | No | Shares `MSK` path (`BT=0.3` ISI unmodeled) |
| `2-FSK` | FSK | 2 | 1 | Yes | Yes | Yes | Yes | Yes | Yes | Pending R2 | Eligible; `2fsk_cp` |
| `4-FSK` | FSK | 4 | 2 | Yes | Yes | Yes | Yes | Yes | Yes | Pending R2 | Eligible; `4fsk_cp` |
| `16QAM` | QAM | 16 | 4 | Yes | Yes | Yes | Yes | Yes | Yes | Pending R2 | Eligible; `16qam_rrc` |
| `32QAM` | QAM | 32 | 5 | **No** | Yes | Yes | Partial | Yes | Yes | No | Missing `astra_synthetic` profile |
| `64QAM` | QAM | 64 | 6 | Yes | Yes | Yes | Yes | Yes | Yes | Pending R2 | Eligible; `64qam_rrc` |
| `256QAM` | QAM | 256 | 8 | Yes | Yes | Yes | Yes | Yes | Partial | No (high SNR) | Eligible for high-SNR extension; `256qam_rrc` |
| `4-ASK` | ASK | 4 | 2 | **No** | Yes | Yes | **Partial** | Yes | Yes | No | Needs envelope AGC + synthetic profile |
| `8-ASK` | ASK | 8 | 3 | **No** | Yes | Yes | **Partial** | Yes | Yes | No | Needs envelope AGC + synthetic profile |
| `OOK` | ASK | 2 | 1 | **No** | Yes | Yes | **Partial** | Yes | Yes | No | Needs envelope AGC + synthetic profile |
| `UNKNOWN` | OOD/Noise | — | — | Noise/OOD | Gate | N/A | N/A | N/A | N/A | N/A | Separate negative/OOD test scenario; never ordinary generator |

---

## 3. Extensible Registry Architecture (`phase2/modulation_registry/`)

- **Registry Pattern (`ModulationRegistry` + `@register_modulation`)**: Stores `ModulationCapabilitySpec` entries declaring canonical name, aliases, family, order, bits/symbol, supported levels (L1–L7), sync/demod plugin hooks, and `benchmark_eligible` flag.
- **Dynamic Benchmark Selection**: R2 benchmark queries `registry.list_eligible(min_level=6)` (yielding the **10** full-chain modulations today: `2-FSK, 4-FSK, BPSK, QPSK, 8PSK, DQPSK, MSK, 16QAM, 64QAM, 256QAM` — exceeding the `>= 8` official minimum without hardcoding).
- **Graceful OOD / Unsupported Handling**:
  - Low confidence (`< 0.30`), high entropy, or noise-like flatness -> status `UNKNOWN` (stops before Path B recovery, preventing false-positive decoded garbage).
  - Recognized family without L5/L6 support -> emits Path A Triage (`ESTIMATED` / `UNSUPPORTED_RECOVERY`) cleanly.
