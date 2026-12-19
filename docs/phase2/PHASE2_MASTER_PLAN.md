# ASTRA — Phase 2 Master Engineering Blueprint

**Project:** ASTRA — Autonomous Signal Triage, Recovery & Analysis  
**Event:** HackWithAditya 2026 (Phase 2 – Grand Finale, 48 Hours)  
**Baseline Commit:** `master @ 52e76dc` (tag `phase-2`)  
**Status:** ARCHITECTURE FREEZE COMPLETE (Ready for Implementation)

---

## Authoritative Document Index

### Core Audit & Architecture
1. [01_CURRENT_STATE_AUDIT.md](./01_CURRENT_STATE_AUDIT.md) — Verified environment, code path, and component classification.
2. [02_REQUIREMENT_TRACEABILITY.md](./02_REQUIREMENT_TRACEABILITY.md) — Official 42-mark Phase-2 requirement matrix (R1–R5, NFR).
3. [03_FINAL_ARCHITECTURE.md](./03_FINAL_ARCHITECTURE.md) — Authoritative 14-stage / 5-layer system architecture & corrections.
4. [04_TECHNOLOGY_STACK.md](./04_TECHNOLOGY_STACK.md) — Single-primary-tech stack & `.venv` installation delta.

### Signal Processing, ML & Recovery
5. [05_DSP_PIPELINE.md](./05_DSP_PIPELINE.md) — Mathematical & algorithmic specification across all 42 responsibilities.
6. [06_MACHINE_LEARNING_ARCHITECTURE.md](./06_MACHINE_LEARNING_ARCHITECTURE.md) — Model registry, SHA-256 hashes, root-cause diagnosis & ML strategy.
7. [07_MODULATION_CAPABILITY_REGISTRY.md](./07_MODULATION_CAPABILITY_REGISTRY.md) — Modulation-agnostic Level 1–7 capability matrix & OOD gating.
8. [08_CANDIDATE_ENGINE.md](./08_CANDIDATE_ENGINE.md) — Multi-hypothesis Top-K beam, pruning & XGBoost/fallback ranking.
9. [09_RECOVERY_ARCHITECTURE.md](./09_RECOVERY_ARCHITECTURE.md) — Two-path (`Path A <=10s` + `Path B`) async lifecycle.

### Backend, Security, Benchmark & Performance
10. [10_API_CONTRACTS.md](./10_API_CONTRACTS.md) — FastAPI REST & SSE endpoints, schemas & rate limits.
11. [11_DATABASE_DESIGN.md](./11_DATABASE_DESIGN.md) — SQLite WAL relational schema & protected artifact storage.
12. [12_SECURITY_ARCHITECTURE.md](./12_SECURITY_ARCHITECTURE.md) — Argon2id, JWT RBAC (`analyst`/`admin`), `403`/`429`, audit trail.
13. [13_BLIND_BENCHMARK_PLAN.md](./13_BLIND_BENCHMARK_PLAN.md) — Zero-oracle 330-capture `0–20 dB` benchmark design.
14. [14_PERFORMANCE_ARCHITECTURE.md](./14_PERFORMANCE_ARCHITECTURE.md) — `<30s` CPU latency budget for `1s @ 1 MS/s` captures.

### Visualization, UI, Testing & Governance
15. [15_VISUALIZATION_ARCHITECTURE.md](./15_VISUALIZATION_ARCHITECTURE.md) — Mandatory vs. optional plots & axis/math specs.
16. [16_UI_AND_ACCESSIBILITY.md](./16_UI_AND_ACCESSIBILITY.md) — `en`/`te`/`hi`, `te-IN` speech, 360px web companion & 5-step onboarding.
17. [17_TESTING_AND_VALIDATION.md](./17_TESTING_AND_VALIDATION.md) — `>=60%` Phase-2 coverage, E2E flow & one-command startup.
18. [18_IMPLEMENTATION_ROADMAP.md](./18_IMPLEMENTATION_ROADMAP.md) — 10-milestone P0–P3 dependency-ordered plan.
19. [19_ARCHITECTURE_DECISIONS.md](./19_ARCHITECTURE_DECISIONS.md) — Architecture Decision Records (ADR-01..ADR-07).
20. [20_BEGINNER_EXPLANATION.md](./20_BEGINNER_EXPLANATION.md) — Plain-language system walkthrough.
21. [21_END_TO_END_EXAMPLE.md](./21_END_TO_END_EXAMPLE.md) — Illustrative `1s @ 1 MS/s` QPSK worked example.
22. [22_TECHNICAL_RISK_REGISTER.md](./22_TECHNICAL_RISK_REGISTER.md) — Prioritized technical risks & mitigations.

### Diagrams & Freeze Report
- [FINAL_ARCHITECTURE.svg](./FINAL_ARCHITECTURE.svg) & [FINAL_ARCHITECTURE.mmd](./FINAL_ARCHITECTURE.mmd)
- [DATABASE_ER.mmd](./DATABASE_ER.mmd)
- [SIGNAL_SEQUENCE.mmd](./SIGNAL_SEQUENCE.mmd)
- [BENCHMARK_ARCHITECTURE.mmd](./BENCHMARK_ARCHITECTURE.mmd)
- [ARCHITECTURE_FREEZE_REPORT.md](./ARCHITECTURE_FREEZE_REPORT.md)
