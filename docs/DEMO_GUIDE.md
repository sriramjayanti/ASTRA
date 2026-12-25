# ASTRA — Click-by-Click Evaluator Demo Guide (`HWA26-WM33`)

Back to [`README.md`](../README.md) · Evidence: [`EVIDENCE.md`](../EVIDENCE.md)

| Step | Screen | Action / Button | Expected Observable Output | Requirement |
|---|---|---|---|---|
| 1 | Login | Enter `analyst` + password from `.env` → Sign In | Routes to **R1 Live Triage**; wrong password shows **401** | R4.1 |
| 2 | **R1** | Choose **`Preset A (cap_0001): QPSK framed telemetry`** → **Start** → wait `Done` → **Stop** → click burst | Auto-queued burst, modulation, baud, CFO, SNR, latency `<= 10 s` | R1.2, R1.3 |
| 3 | **R3** | View active capture `cap_0001` | Plots + **`SYNC` (`0x1ACFFC1D`)**, **`HEADER / LEN`**, **`PAYLOAD` (`9WLAq8eE`)**, **`CRC-16` (`0xB33A · OK`)** | R3.1, R3.2 |
| 4 | **R3** | Click **Export HTML / PDF Report** and **Export .sigmf-meta** | Writes HTML/PDF and SigMF v1.2 pair with reopen confirmation | R3.1, R3.4 |
| 5 | **R3** | Click **Run Batch-50 Folder…** → `docs/r3_demo/batch_50_real/` | 50 rows populated, 0 errors, summary CSV/JSON/HTML saved | R3.3 |
| 6 | **R2** | Read walkthrough → **`View Saved Evidence (315 captures)`** *(or **`Run 300+ Signals`**)* | KPI cards (`93.06%`, `91.36%`, `+73.46 pp`), SNR curve, per-mod bars | R2.1–R2.4 |
| 7 | **R4** | As `analyst`, observe hidden admin cards; click **Test Rate Limit (429)** | Shows **403** / **429** banners without crashing | R4.1, R4.2 |
| 8 | **R4** | Sign out → sign in as `admin` → open **R4** | Admin User Management & Audit Log table visible | R4.4 |
| 9 | Header | Click **`తెలుగు`** / **`हिन्दी`**, resize to `360 px`, click **`? Tour`** | Full localization, voice/chime cue, zero horiz scroll, 5-step tour | R5.1–R5.4 |
