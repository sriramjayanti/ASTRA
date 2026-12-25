# ASTRA — User Guide (`HWA26-WM33`)

Back to [`README.md`](../README.md) · Setup: [`RUNNING_ASTRA.md`](../RUNNING_ASTRA.md)

1. **Install & configure `.env`:** Copy `.env.example` → `.env`, generate `ASTRA_JWT_SECRET`, set your own `ASTRA_ANALYST_PASSWORD` and `ASTRA_ADMIN_PASSWORD` (4–128 chars).
2. **Launch:** Run `.\start_astra_r5.cmd`.
3. **Sign in:** Enter `analyst` or `admin` credentials on the login-first screen (use the Show password toggle to verify typing).
4. **R1 Live Triage:** Pick a recording or **Preset A/B/C**, click **Start**, watch automatic burst detection, click **Stop** to pause replay while keeping the queue, and click any row to inspect metrics and push plots to R3.
5. **R2 Benchmark:** Read the walkthrough card; click **`View Saved Evidence (315 captures)`** for instant graphs or **`Run 300+ Signals`** to execute the benchmark in the background. Hover over chart bars/points for exact values.
6. **R3 Reports:** Inspect Waveform, Welch PSD, Spectrogram, Constellation, candidate rejection reasons, and frame segments (`CRC-16 Pass` on framed captures, `Estimated (Unverified)` on unframed captures with transformer regions). Export HTML/PDF, SigMF v1.2, or run a Batch-50 folder.
7. **R4 Access & Log:** Review active session permissions, test HTTP 429 rate limiting, and (as `admin`) manage users and inspect the JSONL audit trail.
8. **R5 Accessibility:** Switch `EN | తెలుగు | हिन्दी` in the header, toggle **Voice**, resize to `360 px` for stacked mobile cards + bottom navigation, or click **`? Tour`** to replay the 5-step onboarding.
