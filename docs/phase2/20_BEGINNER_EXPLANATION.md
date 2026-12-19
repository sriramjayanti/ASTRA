# ASTRA — Beginner-Friendly Architecture Explanation

## What Problem Does ASTRA Solve?
When an RF receiver records an unknown radio transmission, you get raw numbers (I/Q samples)—not readable text. Normally, you need to already know the modulation type, symbol rate, error correction, and frame layout to decode it. **ASTRA** acts like an automated radio detective: it listens to the signal, figures out *how* it was transmitted, cleans up noise and frequency drift, decodes the bits, checks if the data is valid, and explains every decision.

## How the Two-Path System Works
1. **Listen & Detect (`Stage 0`):** Live SDR or recorded files stream into a ring buffer. When energy rises above background noise, ASTRA automatically crops the burst—no manual trimming needed.
2. **Rapid Triage (`Path A`, <= 10s):** Within seconds, ASTRA estimates *what kind of signal* it is (e.g., QPSK), *how fast* symbols arrive (baud rate), frequency drift (CFO), and signal strength (SNR).
3. **Full Recovery (`Path B`):** In the background, ASTRA locks onto the signal's timing and phase, turns waves into soft bits, undoes bit-scrambling (deinterleaving), fixes transmission errors (FEC), and checks the mathematical checksum (**CRC**). Only CRC-verified payloads are marked `VALIDATED`.
4. **One Brain, Four Views:** All results go into one local SQLite database, powering the **3D Desktop App**, **360px Mobile Web View** (with English/Telugu/Hindi + voice alerts), **PDF/HTML/SigMF Reports**, and **Blind Benchmark Dashboard**.
