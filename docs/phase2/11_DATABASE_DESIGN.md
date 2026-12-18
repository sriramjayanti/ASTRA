# ASTRA — Database & Storage Architecture

**Primary Engine:** Local SQLite (`data/astra_phase2.db`, `PRAGMA journal_mode=WAL; PRAGMA foreign_keys=ON;`) + Protected Local Filesystem (`data/protected_artifacts/`).

---

## 1. Relational Schema & Entities

| Table | Primary Key | Foreign Keys | Key Columns | Indexes |
|---|---|---|---|---|
| `users` | `user_id` (UUID) | — | `username`, `password_hash` (Argon2id), `role` (`analyst` \| `admin`), `is_active`, `created_at` | `UNIQUE(username)` |
| `sessions` | `session_id` (UUID) | `user_id -> users` | `token_jti`, `expires_at`, `revoked` | `idx_sessions_user`, `idx_sessions_jti` |
| `captures` | `capture_id` (UUID) | `uploaded_by -> users` | `source_type` (`sdr`\|`ota`\|`file`), `format`, `sample_rate_hz`, `sample_count`, `sha256`, `artifact_relpath` | `idx_captures_created` |
| `bursts` | `burst_id` (UUID) | `capture_id -> captures` | `start_sample`, `end_sample`, `snr_db`, `peak_power_dbfs` | `idx_bursts_capture` |
| `analysis_jobs` | `analysis_id` (UUID) | `capture_id`, `burst_id`, `created_by -> users` | `status` (`QUEUED`..`VALIDATED`), `top_k`, `triage_latency_ms`, `total_latency_ms`, `error_message` | `idx_jobs_status`, `idx_jobs_capture` |
| `triage_results` | `analysis_id` (PK/FK) | `analysis_id -> analysis_jobs` | `estimated_mod`, `topk_mods_json`, `estimated_baud`, `topk_bauds_json`, `cfo_hz`, `snr_db`, `bandwidth_hz`, `confidence`, `quality_json` | — |
| `candidates` | `candidate_id` (UUID) | `analysis_id -> analysis_jobs` | `modulation`, `symbol_rate_hz`, `initial_conf`, `sync_metrics_json`, `demod_metrics_json`, `recovery_status`, `rejection_reason`, `final_score` | `idx_cands_analysis` |
| `recovery_results` | `analysis_id` (PK/FK) | `analysis_id`, `winning_candidate_id -> candidates` | `interleaver_type`, `fec_code`, `crc_passed`, `frames_json`, `bitstream_regions_json`, `payload_relpath`, `explanation_text` | — |
| `reports` | `report_id` (UUID) | `analysis_id`, `generated_by -> users` | `format` (`html`\|`pdf`\|`sigmf`), `artifact_relpath`, `sha256`, `created_at` | `idx_reports_analysis` |
| `benchmark_runs` | `benchmark_id` (UUID) | `triggered_by -> users` | `seed`, `git_commit`, `dataset_hash`, `modulations_json`, `metrics_json`, `created_at` | — |
| `audit_logs` | `audit_id` (INTEGER AI) | `user_id -> users` | `timestamp_utc`, `action`, `resource_type`, `resource_id`, `status_code`, `client_ip`, `detail_json` | `idx_audit_time`, `idx_audit_user` |

---

## 2. Storage Separation & Concurrency Rules

- **Large IQ & Payload Blobs:** Never stored as SQLite BLOBs. Stored under `data/protected_artifacts/<capture_id>/` with SHA-256 verification and API-mediated downloads only.
- **Concurrency:** SQLite `WAL` mode + `busy_timeout = 5000 ms` + single writer queue or short-lived transactions (`BEGIN IMMEDIATE`) so Path A triage and Path B updates never raise `database is locked`.
- **Retention:** Configurable max local artifact quota; audit logs are append-only (`REVOKE DELETE` convention in application layer).
