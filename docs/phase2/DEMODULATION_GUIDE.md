# ASTRA Phase 2 — Modulation-Aware Demodulation & Framing Guide

- **Registry:** `phase2/modulation_registry/registry.py` dynamically discovers all 15 active modulations + `UNKNOWN` sentinel with L1–L7 capability flags (`list_eligible(min_level=5, require_synthetic=True)`).
- **Framing & CRC-16-CCITT:** `phase2/receiver/recovery_pipeline.py` implements `[SYNC (32b: 0x1ACFFC1D)] [LEN (8b)] [PAYLOAD (N*8b)] [CRC-16-CCITT (16b)]` with vectorized sliding-window Hamming matching (`<= 2` bit errors) and automatic direct/inverted bit-polarity resolution (`180°` BPSK ambiguity).
- **Strict Integrity:** `crc_passed=True` is only returned when the computed CRC-16-CCITT matches the extracted received CRC field. Corrupted bits return `sync_found=True, crc_passed=False`.
