# ASTRA — Data Formats & SigMF Interoperability (`HWA26-WM33`)

Back to [`README.md`](../../README.md) · R3 evidence: [`../../EVIDENCE.md`](../../EVIDENCE.md)

| Format | Details | Validation Rule |
|---|---|---|
| `.iq` / `.bin` / `.npy` | Complex interleaved IQ (`cf32` / `complex64`) | Requires companion `.json` sidecar with `sample_rate` |
| `.wav` | Stereo/mono PCM or float WAV | Sample rate read from WAV header |
| `.sigmf-data` + `.sigmf-meta` | SigMF **v1.2** (`cf32_le`, SHA-512, `core:sample_rate`, `core:frequency`, `annotations`, custom `astra:*` extension) | Missing `.sigmf-meta` or invalid `core:sample_rate` rejected |
| Analyst Reports | HTML (Jinja2) & PDF (ReportLab) | Embed PSD, constellation, chosen params, rejection reasons, frame structure |
| Batch-50 Summary | CSV, JSON & HTML | 1 row per capture + aggregate CRC pass count & elapsed time |
| Audit Log | JSONL (`docs/audit_log.jsonl`) | Append-only UTC events with sensitive fields redacted |
