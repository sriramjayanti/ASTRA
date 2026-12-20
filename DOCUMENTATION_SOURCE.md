# ASTRA — HWA26-WM33 documentation source

This is the controlled Markdown source used to generate `HWA26-WM33_docs.docx` and `HWA26-WM33_docs.pdf`. It contains figure/table directives, page-reference tokens and evidence references. The renderer is `scripts/build_final_docs.py`; the page-number maps are in `.cache/page_map.json`. Do not edit the generated PDF directly when a substantive correction is needed.

# Chapter 2 — Executive Summary

ASTRA is a receive-only, evidence-producing radio signal analysis workstation. It takes complex baseband samples from a declared recorded over-the-air (OTA) capture, a public remote software-defined radio (SDR), or an IQ/WAV/SigMF file, and helps an analyst answer four practical questions: where is a transmission, how was it modulated, how fast are its symbols, and can a framed payload be recovered and verified. The Phase-2 application packages this work in a login-first PySide6 desktop workstation with English, Telugu and Hindi interfaces, audible and visual alerts, a 360-pixel responsive layout, and a five-step reusable tour.

The problem is not simply "classify a signal". A real analyst must determine whether energy is present, distinguish noise from a burst, estimate carrier frequency offset (CFO) and signal-to-noise ratio (SNR), separate modulation from symbol rate, find a frame, validate it with a cyclic redundancy check (CRC), and explain why other hypotheses were rejected. A wrong symbol-rate hypothesis can make a perfectly strong signal fail. ASTRA therefore separates **rapid triage** (modulation, baud, CFO, SNR, confidence) from **full evidence-beam recovery** (synchronisation, demodulation, CRC-16 scanning, payload extraction). The R2 measured benchmark evaluates the blind receiver on 324 synthetic impaired captures plus 18 out-of-distribution (OOD) controls, while R1 evaluates near-real-time operation on real recorded OTA streams and three genuinely live remote public KiwiSDR receptions. R3 exports HTML and PDF analyst reports, SigMF-compatible recordings, and 50-capture batch summaries. R4 protects the API and the payload display with real bcrypt/JWT authentication, role and resource checks, rate limits, and an audit log. R5 localises the reference screens and adds a desktop accessibility audit.

The most important measured result is the value of **evidence-beam search**. In the official R2 artifact, Top-1 CRC recovery at SNR at or above 12 dB was 17.90% (29 of 162), while the Top-48 beam reached 91.36% (148 of 162). The absolute gain was **73.46 percentage points**, and 119 captures were rescued by the beam. All 148 passes had exact payloads; there were zero false positives. Classification at SNR at or above 10 dB reached 93.06% (201 of 216) with the calibrated fusion model, while 9 out of 9 modulations met the 80% per-modulation recovery threshold at or above 12 dB. The independent R2 results, not training metrics, are the headline evidence.

The R1 artifact records 22 automatically detected and triaged bursts across three recorded OTA streams and three live remote KiwiSDR streams, with 22/22 estimates and a maximum capture-completion-to-triage time of **2,433.75 ms** against the 10 s target. No local RTL-SDR hardware is attached; recorded replay is clearly labelled as replay and the live source is clearly labelled as a remote public KiwiSDR. That limitation is reported rather than hidden. R3 produced real HTML/PDF reports and SigMF pairs. A 50-signal blind GUI test set was also generated with separate ground truth. The legacy fast path passed 16/50; adding the R2 Top-48 fallback raised this to **42/50**, with 42/42 payloads exact and zero false positives, at the cost of 284.7 s for the batch. The remaining eight failures stayed in the denominator.

R4 was exercised through the real FastAPI application in-process. Analyst credentials received real HTTP 403s for admin and audit endpoints, malformed inputs received 422 responses, the login limiter returned 429, and the admin audit view showed real user, time, action, resource and status rows. Passwords are bcrypt-hashed; JWT secrets and bootstrap passwords live only in the gitignored `.env`; responses and logs omit sensitive fields. R5 has a working language switch for the login screen and the R1–R4 reference screens, a persistent choice, five-step translated onboarding, an upward-compatible voice fallback, and a desktop audit scoring 100/100 with 0 critical issues at 360 px (18/18 checks). The legacy advanced Workstation canvas remains English and is not claimed as fully localised; native Telugu/Hindi speech voices are not installed on the build host.

[[TABLE:reqsummary|Executive requirement summary and evidence status.|All requirements]]

| Requirement group | Official acceptance focus | Result in this documentation | Status |
|---|---|---|---|
| R1 Live SDR and streaming triage | Source, automatic bursts, four estimates in 10 s, three real transmissions | 3 declared OTA replays plus 3 live remote KiwiSDR streams; 22/22 triaged; max 2.43375 s | VERIFIED with stated remote-SDR limitation |
| R2 Blind recovery benchmark | 300+ captures, 8+ modulations, 0–20 dB; 90% classification and 80% recovery targets; Top-1 vs Top-K | 324 + 18 OOD, 9 modulations, seed 20261219; 93.06% fusion; 91.36% Top-48; +73.46 pp | VERIFIED |
| R3 Analyst report and explainability | HTML/PDF report, frame structure, 50-capture batch, SigMF | Report and frame evidence; 50-signal GUI batch improved 16→42 with fallback; SigMF round-trip | VERIFIED; SigMF external-reader check remains supporting evidence |
| R4 Role-based access and protection | Two roles, 403, validation, 429, hashed secrets, audit | Real API login, 403/422/429, payload gating, JSONL audit, admin view | VERIFIED |
| R5 Telugu/Hindi and accessibility | All screens, visible/audible alerts, 360 px, Lighthouse/Scanner, onboarding | R1–R4/login/onboarding localised; 360 audit 100/100; voice fallback; onboarding 5 steps | R5.1 PARTIAL (legacy Workstation); others supported |
| NFR | 1 MS/s under 30 s, 60% coverage, integration test, one command | 22.69 s CPU; 92 tests; Phase-2 production coverage 75.18%; named integration tests; start script + README | VERIFIED; clean-profile install remains a stated limitation |

**Evidence status vocabulary used throughout:** VERIFIED means the repository contains a real run, test or artifact that supports the acceptance criterion and was rechecked for arithmetic. SUPPORTED BY STORED EVIDENCE means the implementation and stored artifacts support the claim, but a required external or host-specific check was not independently repeated. PARTIAL means a named sub-scope remains incomplete. UNVERIFIED would mean no adequate evidence; no requirement is marked UNVERIFIED in this report. The evidence index in `EVIDENCE.md` and the audit in `DOCUMENTATION_AUDIT.md` keep the distinction.

# Chapter 3 — Problem Statement

Radio frequency communication uses electromagnetic waves to carry information. A transmitter converts bits into symbols, maps those symbols to amplitude, phase or frequency states, shapes them and up-converts them to a carrier. A receiver samples the signal and produces in-phase and quadrature samples, written as a complex sequence x[n] = I[n] + jQ[n]. The analyst sees those samples, a sample rate and a source history; the original message, modulation, symbol rate, frame format and channel are not generally known.

The practical problem has several distinct layers. **Signal detection** asks whether energy above the noise floor exists. **Burst detection** asks where a transmission starts and ends. **Classification** asks which modulation family or scheme is plausible. **Parameter estimation** asks for symbol rate, CFO and SNR. **Synchronisation** aligns a local receiver with the incoming carrier and symbol timing. **Demodulation** turns samples into symbols and hard or soft bits. **Channel decoding** corrects errors where FEC is present. **Frame validation** looks for a known structure and a CRC. **Payload interpretation** asks what the verified bytes mean at the application layer. These are different questions; a classifier can be right while a frame is not recovered, and a recovered bitstream without a frame check is not a verified payload.

Consider an authorised wireless sensor that sends a short telemetry frame once per minute. The frame contains a known sync word, a length field, eight payload bytes and a CRC-16. The sensor may be on an ISM band, use a low-duty-cycle burst, and be observed through a low-cost receiver or a public network SDR. The receiver's recording is a mixture of thermal noise, possible multipath, a carrier offset, unknown timing and a modulation that may be one of several legal types. If the analyst manually crops the wrong region, estimates the wrong baud, or mistakes one modulation for another, the frame will not be validated. Repeating this manually for every capture is slow and difficult to defend in a review.

ASTRA addresses the chain by making each decision inspectable. A burst is detected by the streaming layer and queued; rapid triage gives a compact first view; full recovery evaluates multiple modulation and baud hypotheses and accepts only a CRC-verified frame; reports show the accepted and rejected candidates; the analyst can export HTML, PDF and SigMF evidence. A missing frame is not presented as a failed CRC calculation: the statuses `FRAME_NOT_FOUND`, `CRC_FAIL`, `CRC_UNAVAILABLE` and `CRC_PASS` are kept distinct.

The problem is also social and operational. Spectrum monitoring laboratories, RF engineers, IoT manufacturers, communication researchers and students need tools that are reproducible, secure and understandable. A single unexplained accuracy number is not enough: the report must show the dataset, the seed, the split, the metric denominators, the independent evaluator and the failure cases. ASTRA therefore treats the benchmark as an experiment with separated ground truth, not as an interface that displays a hardcoded result.

# Chapter 4 — Target Audience and Real-World Applications

[[TABLE:audience|Target audiences, existing workflows and ASTRA usefulness.|R5 audience context]]

| Audience | Existing workflow | Problem | How ASTRA helps | Practical benefit |
|---|---|---|---|---|
| RF engineers | Spectrum analyser or SDR GUI; manual burst inspection; ad hoc scripts | Separate tools for detection, classification, demodulation and reporting; weak audit trail | R1 triage, R2 beam, R3 reports, R4 audit and R5 localisation in one workstation | Faster repeatable investigation with evidence instead of screenshots |
| Telecommunication engineers | Link design, constellation and BER tools; often known modulation | Unknown or impaired captures require hypothesis testing | Multi-hypothesis recovery and candidate rejection reasons | A defensible path from waveform to frame or explicit failure |
| Spectrum monitoring laboratories | Scanner captures; manual classification; spreadsheet logs | Volume, repeatability, role separation and audit | Batch-50, CRC-gated payloads, RBAC and audit log | Consistent triage and traceable access; no transmission capability |
| IoT manufacturers | Controlled device logs and test instruments | Field recordings have unknown timing, channel and format | Recorded OTA replay, burst gate, frame structure and SigMF export | Investigate field captures without modifying the device |
| Communication researchers | MATLAB/Python notebooks; personal datasets | Hard to compare methods on identical blind captures | Fixed-seed generator, separated ground truth, Top-1/Top-K comparison and latency | Reproducible baseline with explicit denominators and limitations |
| Universities and students | Theory plus a flowgraph or script | A large gap between textbook formulas and an end-to-end evidence trail | Learn-by-inspection interfaces, localisation, onboarding and a small blind test set | See classification, recovery, CRC and security in one workflow |
| SDR developers | GNU Radio flowgraphs, custom demodulators | Reuse and evaluation across formats; result provenance | Real loaders, SigMF, evidence outputs and API-backed roles | A test bench for receive-only pipelines |
| Authorised RF monitoring organisations | Mixed tools and manual review | Protection of captures/payloads and auditability | Authentication, resource scoping, redaction and admin-only audit | Controlled access to sensitive recordings and recovered data |

These are target applications, not claims of commercial deployment. The secure and local nature of ASTRA is useful where data must stay on the workstation. The receive-only design and the explicit rejection of transmission are part of the responsible-use boundary.

# Chapter 5 — Existing Approaches and Proposed Solution

Conventional workflows use three main families. General-purpose SDR frameworks, such as GNU Radio, give engineers building blocks (sources, filters, synchronisers, demodulators and sinks) and are excellent when the waveform is known. They require a flowgraph and human decisions for unknown signals. Test instruments and spectrum-analysis software provide high-quality measurement of amplitude, frequency and power; they are not automatically a frame-recovery system and generally do not produce an auditable multi-hypothesis payload workflow. Machine-learning modulation-classification research often reports classification accuracy on a labelled dataset; a modulation label alone does not recover a frame, estimate the baud for a particular capture, or validate a CRC.

ASTRA does not claim that those tools lack capabilities. It integrates a specific chain for the unknown-signal question: a streaming burst detector, a two-network classifier with calibrated fusion, a symbol-rate ranker, a candidate beam, synchronisation and demodulation, CRC validation, payload extraction and analyst reporting. Its novelty is not a new modulation-classification theorem. Its contribution is the **integration and evidence discipline** around the chain: blind experiments with separated ground truth, an explicit Top-1 versus Top-K comparison, a visible distinction between a frame failure and a CRC failure, and a desktop workflow that keeps the security and accessibility boundary in the same product.

[[TABLE:approaches|Qualitative comparison of conventional approaches and ASTRA Phase-2. No direct benchmark against third-party tools was performed.|R2 context]]

| Capability | GNU Radio | Spectrum analyser / SDR viewer | ML classifier alone | ASTRA Phase-2 |
|---|---|---|---|---|
| Flexible SDR flowgraph | Yes, by construction | Usually vendor-specific | No | Uses recorded SDR/OTA and public remote SDR sources |
| Automatic burst gate and queue | Depends on flowgraph | Often visual | No | Implemented R1 streaming gate and queue |
| Blind modulation + baud beam | Custom | No | Usually classification only | Implemented, measured R2 |
| Frame/CRC recovery and payload | Custom flowgraph | No | No | Implemented; CRC-gated |
| Analyst explanation and export | External scripts | Screenshot/report export | Usually metrics only | R3 HTML/PDF/SigMF |
| Secure roles and audit | External | Varies | No | R4 real API, bcrypt/JWT, audit |
| Telugu/Hindi and onboarding | External | Varies | No | R5 localisation and 5-step tour |

The supplied baseline architecture is included as a historical target in Chapter 7. It labels a "Secure FastAPI Service", a "Shared Results Database" and a "Responsive Mobile Interface". The implemented Phase-2 application is a **local PySide6 desktop monolith with an in-process FastAPI application**; the "mobile" requirement is met by the 360 px desktop layout, not by a separate web application. The actual diagram in Chapter 7 reconciles these differences.

# Chapter 6 — Innovation and Technical Contributions

The first contribution is a hybrid DSP and machine-learning chain that preserves the distinction between a hypothesis and evidence. The classifier supplies ranked modulation probabilities; the symbol-rate estimator supplies ranked baud hypotheses; the candidate engine evaluates combinations; synchronisation, demodulation and CRC decide whether a frame is real. No ground-truth file is supplied to the inference functions, and a recovered payload is published only after the independent CRC check.

The second contribution is the measured Top-1 versus Top-K experiment. At SNR at or above 12 dB, Top-1 recovered 29 of 162 captures (17.90%), while the Top-48 evidence beam recovered 148 of 162 (91.36%). The beam rescued 119 captures, with no false positives. This is an actual measured argument for multi-hypothesis recovery, not a slogan: the highest-probability modulation alone is frequently not the candidate that produces a valid frame.

The third contribution is a reproducible blind methodology. The R2 dataset has 324 signal captures and 18 separately reported OOD controls, nine modulation schemes, SNR from 0 to 20 dB and fixed seed 20261219. A run ID, dataset hash, checkpoint hashes and per-capture rows are stored. The evaluator receives ground truth only after inference. The report keeps the OOD controls out of the main denominator and reports false positives explicitly.

The fourth contribution is an evidence-first analyst workflow. R3 exports HTML and PDF reports with spectrum, constellation, chosen parameters and rejection reasons; it writes SigMF v1.2 pairs; and it processes a folder of 50 captures. The R3 batch path was further improved after the initial test: a legacy fast path that passed 16 of 50 blind GUI signals was combined with an R2 Top-48 fallback, raising it to 42 of 50 with exact payloads on every pass and no false positives. This is a measured engineering improvement, not a change to ground truth.

The fifth contribution is the secure desktop boundary. R4 uses bcrypt, JWT, role checks, resource-scoped access, validation, rate limiting and an audit log. The GUI exposes the FastAPI application in-process so that the demonstration does not require an external server, while the same ASGI application remains available to an ASGI server. The R4 audit screenshot is from the real API state, not a mocked banner.

The sixth contribution is accessibility and localisation as part of the evidence, not an afterthought. The R5 implementation includes translation resources, persistent state, a language switch across the login and R1–R4 reference screens, visual alert icons and colours, voice/buzzer fallback, a 360 px layout with bottom navigation and card tables, a five-step tour, and an automated desktop audit. The report states exactly where this is complete and where the legacy Workstation canvas or native Telugu/Hindi voices remain limited.

# Chapter 7 — Complete System Architecture

[[FIG:arch|diagrams/fig_architecture.png|Implemented architecture: login-first PySide6 workstation, R1 streaming path, R2/R3 recovery path, evidence and report layer, R4 in-process API and R5 services.|All requirements]]

The implemented architecture is a local Python monolith. The PySide6 application is the primary operator surface. It starts on a login screen; after a successful real API login, R1 through R4 are available as tabs. R1 owns the replay/live source, the energy burst gate and the queue. R2 owns the benchmark runner and loads the stored official artifact for display. R3 owns the analyst report, SigMF export and batch runner. R4 owns the in-process FastAPI client, role state, resource checks and audit view. R5 is cross-cutting: language, voice, alert banner, onboarding and the 360 px layout apply to the shared shell and the R1–R4 screens.

[[FIG:baseline|diagrams/supplied_baseline_architecture.png|Supplied baseline architecture drawing. It is the project's original target diagram; the reconciled implemented architecture is above. The baseline's SQLite "shared results database" and separate responsive web interface are design targets, not the current implementation.|Architecture context]]

The baseline drawing is useful as a history of the intended flow: sources, secure service, streaming, DSP, modulation intelligence, symbol-rate estimation, candidate engine, two paths, results and four outputs. Reconciliation with the source tree gives the following corrections. The implemented "shared results" are local JSON/JSONL and output files plus in-memory state, not a SQLite service. The "responsive mobile interface" is a responsive 360 px PySide6 layout, not a separate web application. The "secure FastAPI service" runs in-process through Starlette's TestClient for the desktop demo; the ASGI app remains packaged in `phase2/api`. R1 uses recorded OTA and a public remote KiwiSDR rather than a local RTL-SDR. The legacy Workstation canvas is retained for compatibility but is outside the R5 reference screens.

[[FIG:ml|diagrams/fig_ml_architecture.png|Modulation and symbol-rate intelligence: two residual classifiers, RF support, calibrated fusion, XGBoost symbol-rate ranking and the Top-48 evidence beam.|R2.2 / R2.4]]

The 42 technical points are grouped into six requirements. The architecture does not confuse the number of trained modulation classes with the number of processing stages. The deployed checkpoints advertise a 16-class training universe; the benchmark eligibility rule intersects the modulation registry's recovery-capable set with the checkpoint-trained classes and selects nine signal classes: BPSK, QPSK, 8PSK, 2-FSK, 4-FSK, MSK, 16QAM, OOK and 4-ASK. The pipeline has 14 canonical processing stages after acquisition; older documents used 15 or 16 labels. This report uses "Stage 0: acquisition/streaming/burst gate" plus Stages 1–14, and identifies the two Paths A/B.

[[FIG:dsp|diagrams/fig_dsp_pipeline.png|Implemented DSP and recovery pipeline. The R2 recovery path uses synchronisation, demodulation and CRC-16; interleaver/FEC modules exist in the codebase but are not part of the official R2 uncoded frame benchmark.|R1 / R2 / R3]]

The full pipeline begins with `load_iq_file`, which supports `.npy`, mono/stereo WAV, `.sigmf-data/.sigmf-meta`, `.iq` and `.bin`. R1 chunks a source into 4,096-sample blocks, adds quiet noise guards, and applies an energy gate with +8 dB threshold, two-chunk hold and an explicit continuous-stream fallback. R3 reads a selected burst or the verified `cap_0001` artifact, renders the plots and sends the result to the report generator. R2's evidence-beam path is implemented in `phase2/mentor_demo/r2_benchmark.py` and `phase2/reporting/r2_fallback.py`.

[[FIG:beam|diagrams/fig_candidate_beam.png|Candidate generation and evidence ranking. The beam is bounded, and the winner is selected only by CRC evidence; payload comparison happens after inference.|R2.4]]

The candidate beam uses a bounded budget: top modulation hypotheses and top baud hypotheses, combined with registry compatibility, SPS gates and transition/harmonic baud candidates. Every candidate is passed through real synchronisation and demodulation and a CRC-16 scan. The search stops on a CRC-valid candidate. A CRC failure and a frame-not-found outcome remain distinct. In the official R2 run, 119 captures were rescued by this search compared with Top-1.

[[FIG:blind|diagrams/fig_blind_separation.png|Blind benchmark separation. The receiver receives IQ, sample rate and an anonymous capture identifier; ground truth is joined only by the independent evaluator after predictions are stored.|R2.1]]

The blind design is visible in the artifact: the receiver gets IQ data, sample rate, a capture identifier and no modulation, SNR, baud or payload. The generator, manifest, evaluations and artifact are separate. OOD controls (noise, two-tone CW and chirp) are reported separately: all 18 were predicted UNKNOWN and none produced a CRC pass.

[[FIG:auth|diagrams/fig_auth.png|Authentication and authorization: real login, JWT session, role and resource checks, rate limiting, protected endpoints and admin-only audit.|R4.1–R4.4]]

R4 uses the real FastAPI app. `POST /auth/login` verifies bcrypt-hashed credentials and returns a short-lived JWT; the token is held in memory. The UI exercises the app through Starlette's in-process TestClient, so the same routes, validation, rate limits and audit logger are used. The role matrix and resource policy are in `astra_gui/src/core/rbac.py`; the API endpoints are in `phase2/api/server.py`.

[[FIG:reporting|diagrams/fig_reporting.png|Analyst reporting and export workflow: report rendering, SigMF export, batch processing, reopen verification and role-gated payload display.|R3.1–R3.4]]

R3's report generator uses ReportLab/Jinja2. The UI shows the time-domain waveform, Welch PSD, waterfall/spectrogram, constellation and eye diagram, with captions explaining the axes. The exported report contains the chosen parameters, candidate rejection reasons, frame structure and recovered payload when authorised. SigMF export writes a cf32_le `.sigmf-data` file and a `.sigmf-meta` document with captures, annotations, hashes and custom `astra:*` recovery fields.

[[FIG:deployment|diagrams/fig_deployment.png|Local deployment: Windows/Python environment, PySide6 workstation, in-process FastAPI, local modules/checkpoints, outputs and optional receive-only KiwiSDR network access.|NFR.4]]

The deployment is deliberately local. Python 3.10.11 runs from the project `.venv`; PySide6, NumPy, SciPy, PyTorch, scikit-learn, XGBoost, ReportLab, Jinja2, FastAPI and Pydantic are installed locally. The only external network dependency in the supported R1 flow is the public KiwiSDR receiver; recorded OTA and file analysis work offline. Model files live under `models/` and `checkpoints/`; the manifests and hashes are in `models/model_manifest.json`. Secrets are in `.env`, which is gitignored.

# Chapter 8 — Technology Stack

[[TABLE:techstack|Implemented technology stack, versions verified in the local environment, and integration points.|NFR.4]]

| Technology | Verified version | Purpose | Component | Integration / source |
|---|---:|---|---|---|
| Python | 3.10.11 | Runtime | Whole application | `.venv`; `pyproject.toml`, `requirements.txt` |
| NumPy | 2.2.6 | IQ arrays, vector operations | DSP, ML, GUI | All `astra_*` modules |
| SciPy | 1.15.3 | Filtering, Welch, WAV and signal routines | DSP, loaders | `astra_cli/analyze.py`, `phase2/reporting` |
| PyTorch | 2.6.0+cu124 | 1D ResNet and 2D CNN | Modulation intelligence | checkpoints loaded via `astra_fusion` |
| scikit-learn | 1.7.2 | Random Forest support, calibration, model utilities | RF support / fusion | `checkpoints/random_forest_support.joblib` |
| XGBoost | 3.2.0 | Symbol-rate ranker, pipeline scoring | R1/R2/R3 | `astra_symbol_rate`, `astra_pipeline_scorer` |
| Joblib | 1.6.0 | Serialised sklearn/XGBoost artifacts | Model loading | `checkpoints/` |
| PySide6 | 6.11.2 | Desktop UI, threads, 2D/3D views | Login, R1–R5 | `astra_gui/` |
| PyQtGraph | 0.14.0 | Waveform, PSD, constellation, benchmarks | R1–R3 plots | `astra_gui/src/widgets` |
| FastAPI | 0.115.6 | Auth, validation, protected endpoints | R4, R3 API | `phase2/api/server.py` |
| Pydantic | 2.9.2 | Request validation | R4/R3 API | `phase2/api/server.py` |
| Starlette TestClient | 0.41.3 | In-process API client for desktop demo | R4 UI | `astra_gui/src/widgets/r4_access_tab.py` |
| PyJWT | 2.10.1 | Signed access tokens | R4 | `phase2/security/auth.py` |
| bcrypt | 4.2.1 | Password hashing | R4 | `phase2/security/auth.py` |
| ReportLab | 4.2.5 | PDF analyst reports | R3 | `phase2/reporting/report_generator.py` |
| Jinja2 | 3.1.6 | HTML report templates | R3 | `phase2/reporting/report_generator.py` |
| SigMF writer/reader | local implementation | Interchange metadata/data | R3 | `phase2/reporting/sigmf_export.py` |
| pytest | 9.1.1 | Automated tests | All | `tests/`, `astra_gui/tests/`, `phase2/tests/` |
| Docker / Compose | definition (not runtime-pinned) | Headless smoke/health/security CI environment | Release CI | `Dockerfile`, `docker-compose.yml` |
| GitHub Actions | workflow definition | Hosted smoke, health, security and Docker build | Release CI | `.github/workflows/ci.yml` |
| coverage / pytest-cov | 7.16.2 / 7.1.0 | Statement coverage | NFR.2 | `verification/release_coverage.json` |

The package list and versions are drawn from the verification run (`verification/run_20261220_113623/packages.txt`) and `requirements.txt`. The implemented desktop runtime does not require Redis, PostgreSQL, a SQLite service, Docker or a paid API. The repository also includes a headless `Dockerfile`, `docker-compose.yml` services for smoke, health and R4 security, and a GitHub Actions workflow in `.github/workflows/ci.yml`; these are CI/smoke definitions for the release, not a dependency of the local desktop app. A local Docker run and a hosted Actions execution were not independently rerun for this report, so no Docker/CI pass is claimed. The baseline design named a shared SQLite store and a separate responsive web client; this report treats those as proposed architecture, not as implemented Phase-2 dependencies.

# Chapter 9 — RF and Digital Communication Fundamentals

A **radio frequency** signal is an electromagnetic wave used to carry information. A **carrier** is the high-frequency oscillation; **baseband** is the information-bearing waveform before up-conversion. A receiver down-converts and samples the signal. **In-phase (I)** and **quadrature (Q)** samples represent the complex envelope; the pair is a two-dimensional vector. A complex sample is x[n] = I[n] + jQ[n]. Its magnitude is |x[n]| = sqrt(I[n]^2 + Q[n]^2), its instantaneous power is P[n] = I[n]^2 + Q[n]^2, and its phase is atan2(Q[n], I[n]). Phase changes carry PSK/QAM information; amplitude changes carry ASK/QAM information; frequency changes carry FSK/CPM information.

**Sampling rate** Fs is samples per second. The Nyquist principle says a real signal band-limited to B requires Fs > 2B; for complex baseband, the usable span is approximately Fs. **Bandwidth** is the occupied spectral width. **Frequency offset (CFO)** is the difference between the receiver's tuned frequency and the signal's centre. **SNR** compares signal power with noise power. **Noise floor** is the measured background power. **AWGN** is additive white Gaussian noise. **Multipath** produces delayed copies that cause frequency selectivity and timing spread. **Timing offset** is the unknown symbol boundary; **phase offset** is the unknown carrier phase. **Symbol** is one mapped modulation state; **bit rate** Rb = Rs log2(M) for uncoded M-ary modulation; **samples per symbol** is SPS = Fs / Rs; a capture of N samples lasts T = N / Fs. For a 192 kHz capture, SPS 8 means 24 ksymbol/s. **Constellation** is the plot of symbols in the I-Q plane. A **frame** is a structured group of bits; a **preamble/sync word** helps find it; a **header** carries length or control; the **payload** carries data; a **CRC** detects accidental errors; **FEC** adds redundancy to correct errors; **interleaving** spreads burst errors; **LLRs** express soft bit evidence.

The engineer must avoid mixing these levels. A classifier might report QPSK while the true modulation is 8PSK because the constellation is noisy; the correct 8PSK hypothesis may still exist in the top-K beam. A symbol-rate estimator might report 15.7 kHz for a true 12 kHz signal, so the frame is not found. A CRC failure is an integrity result; a missing sync word is a framing result. ASTRA's status model keeps them separate.

**Equations used in the implementation (explanatory):** `SNR_dB = 10 log10(P_signal / P_noise)`; `SPS = Fs / Rs`; `T = N / Fs`; `Rb = Rs log2(M)` (uncoded M-ary); `LLR(b_i) ≈ (1/σ²)(min_{s∈S_i(0)}|y-s|² - min_{s∈S_i(1)}|y-s|²)` for a max-log approximation. The estimator uses windowed spectral and cyclostationary evidence; the equations explain the quantities being estimated, not a claim that every stage is a closed-form optimum.

# Chapter 10 — Digital Signal Processing Implementation

[[FIG:r1_waveforms|figures/fig_r1_waveforms_evidence.png|R1 recorded/live waveform evidence generated by the real streaming experiment. The figure is an analysis artifact; it is not a synthetic UI screenshot.|R1.2]]

The ingestion layer is `astra_cli/analyze.py:load_iq_file`. It supports `.npy`, `.wav` (mono via analytic Hilbert transform, or stereo I/Q), `.sigmf-data`, `.sigmf-meta`, `.iq` and `.bin` with metadata checks. WAV stereo I/Q is scaled by the PCM maximum; raw files need a sidecar or a supplied sample rate. R1's `ChunkReplayWorker` re-reads the selected source, pads short captures with a quiet guard, emits 4,096-sample blocks and records a source label and sample rate. The reference R1 demo kept the original sample rates (192 kHz, 128 kHz, 43.75 kHz and ~12 kHz live).

The streaming burst gate is not manual cropping. R1 tracks a robust noise floor and compares block power with a +8 dB threshold; a two-chunk hold prevents premature cut-off; if a stream never crosses the gate it is explicitly acknowledged by the continuous fallback rather than silently claimed as a burst. The queue has ordered statuses and a maximum continuous-burst limit, with a visible 100-burst notification. R1 evidence records 22 detections across six streams, 0 dropped and a maximum queue depth of 2.

Spectral processing uses windowed spectra (Welch PSD for display and features) and STFT/spectrogram windows for the 2D classifier. The source `phase2/investigation/engine.py` estimates spectral SNR; the UI displays 95% occupied bandwidth, SNR and coarse CFO. The `R3` plots show the time envelope, Welch PSD, waterfall, constellation and eye diagram; captions under each plot state the axes and what an analyst should infer. Oversized captures are handled by bounded views and selected windows rather than an unbounded GUI operation.

The R1 triage artifact reports mean detection 136.14 ms, DSP 7.21 ms, model inference 752.92 ms and symbol-rate estimation 434.57 ms, with a mean capture-completion-to-triage time of 1,129.36 ms and maximum 2,433.75 ms. These figures are from the 22-burst R1 run and include queue wait; they are not model-only timings. The later R3 deep fallback is slower and is reported separately: R1 deep retry on `sig_001.wav` took 50.8 s and is labelled `Slow`; it must not be confused with the rapid-triage SLA.

[[FIG:r1_latency|figures/fig_r1_latency.png|R1 latency components for 22 bursts. The dashed target is 10,000 ms; the log axis shows the margin.|R1.3]]

# Chapter 11 — Machine Learning Architecture

[[FIG:r2_models|figures/fig_r2_model_comparison.png|Independent R2 comparison at SNR at or above 10 dB: calibrated fusion, ResNet1D and Spectrogram CNN top-1 accuracy on the same 216 captures.|R2.2]]

The deployed model manifest identifies a ResNet1D raw-IQ branch, a spectrogram CNN branch, a learned fusion calibration and an XGBoost symbol-rate ranker. The 1D branch consumes a [2, 2048] real/imag window and uses residual convolutions, batch normalisation, GELU activations, multi-scale kernels and a 256-dimensional embedding before classification. The 2D branch consumes a [1, 128, 128] log-power spectrogram and uses 2D residual blocks with squeeze-and-excitation channel attention, pooling and a 256-dimensional embedding. The source implementations are in `astra_modulation_v2/models/resnet1d.py` and `spectrogram_cnn.py`; the deployed checkpoint metadata is in `models/model_manifest.json`.

The fusion model combines the branches with calibrated weights. The R2 artifact records 0.65 for the 1D branch and 0.35 for the 2D branch, with temperature T = 1.5 and statistical prior gating. The benchmark uses three overlapping 2,048-sample windows and averages the per-window predictions. The model universe recorded in the manifest has 16 trained labels, while the R2 eligibility rule selects nine recovery-capable signal labels. That distinction matters: the model can output a class that is not in the recovery benchmark; the benchmark does not silently count those labels. OOD controls were all predicted UNKNOWN.

The independent R2 results are: Top-1 overall 83.95% (272/324), Top-3 94.75% (307/324) and macro-F1 85.14% for fusion. At SNR at or above 10 dB, fusion was 93.06% (201/216), ResNet1D 92.59% (200/216), the spectrogram CNN 83.80% (181/216), and fusion Top-3 100%. At or above 12 dB, Top-48 CRC recovery was 91.36% (148/162) and Top-1 was 17.90% (29/162). The exact per-modulation recovery values were BPSK 18/18, QPSK 17/18, 8PSK 15/18, 2-FSK 17/18, 4-FSK 16/18, MSK 15/18, 16QAM 17/18, OOK 17/18 and 4-ASK 16/18. Training/validation metadata is stored separately and is not used as the headline independent result.

[[FIG:r2_acc|figures/fig_r2_accuracy_vs_snr.png|R2 Top-1 accuracy vs SNR for fusion, ResNet1D and Spectrogram CNN. The 90% acceptance line applies at SNR at or above 10 dB.|R2.2]]

[[FIG:r2_conf|figures/fig_r2_confusion_matrix.png|R2 fusion confusion matrix over all 324 signal captures. Rows are ground truth, columns are predicted; diagonal cells are correct.|R2.2]]

The symbol-rate estimator combines a cyclostationary/square-law envelope spectrum and an instantaneous-frequency candidate generator with an XGBoost ranker. A generic transition-rate estimator contributes additional candidates, and harmonic/fractional derivatives of blind rates are placed in the search beam. This is why the number of evaluated candidates is larger than the number of modulation classes and why increasing legacy Top-1 alone was not enough. The fallback in R3 uses the same evidence-beam implementation; it does not use ground truth.

# Chapter 12 — Datasets and Experimental Methodology

[[FIG:r2_dataset|figures/fig_r2_dataset_design.png|R2 dataset design: 324 signal captures, 36 per modulation, 54 per SNR and 18 separately reported OOD controls. Fixed seed 20261219.|R2.1]]

Three data domains are kept separate. The **classification training/validation domain** is described by the model manifest as CSPB.ML.2018R2 plus a Locked10 synthetic set. The **R2 blind benchmark domain** is generated by `phase2/mentor_demo/r2_benchmark.py` with seed 20261219: 324 signal captures (9 modulations × 6 SNR levels × 6 captures) and 18 OOD controls. Each capture is 4,096 complex samples at 192 kHz with an 8-byte payload in a 120-bit frame [SYNC 32][LEN 8][PAYLOAD 64][CRC-16] and synthetic channel impairments. The **real R1 domain** consists of three recorded OTA streams and three live remote KiwiSDR receptions; it is not used to claim R2 accuracy because it has no reference labels. A separate 50-signal GUI test set was generated later with ground truth kept outside the blind folder; its purpose is the R3 batch/fallback study, not the official R2 denominator.

The R2 ground truth is stored separately from the blind manifest and IQ data. The receiver is given only the sample rate, an anonymous capture identifier and the IQ array. The evaluator joins predictions to ground truth after inference. The reference run reports 324 unique payloads, zero duplicates, zero dataset-hash overlap with the existing training dataset, and a dataset hash beginning `5298028295001bb2`. The 18 OOD controls are noise, two-tone CW and chirp; none should pass CRC. All were predicted UNKNOWN and zero produced a CRC pass.

The methodology keeps denominators explicit. Classification accuracy at or above 10 dB uses all 216 eligible captures, including mistakes; recovery at or above 12 dB uses 162 eligible captures and includes missing frames and CRC failures. OOD controls are excluded from the main accuracy/recovery denominators and reported separately. The Top-1 and Top-K arms use the same captures, checkpoints, preprocessing and configuration; only the number of hypotheses changes. This controlled pairing is what supports the +73.46 percentage-point claim.

The 50-signal GUI set uses the same nine benchmark modulations, 4,096 samples, 192 kHz, eight-byte payloads, the 120-bit frame profile, feasible SPS values and a high-SNR subset of 12/15/20 dB. It was generated with a separate manifest under `outputs/gui_test_50/`; the `blind/` folder contains only WAV files and the ground truth lives in `ground_truth/`. This separation is the same principle as R2.

# Chapter 13 — Multi-Hypothesis Candidate Engine

The candidate engine is the bridge between "the classifier thinks QPSK" and "a frame was actually recovered". It builds hypotheses from the calibrated fusion top-K, the symbol-rate route (XGBoost ranker plus transition/harmonic evidence), registry compatibility and an SPS lower bound. The official R2 beam uses K = 48, top-4 modulation hypotheses and top-24 baud hypotheses before compatibility and budget limiting. A candidate is evaluated only through real synchronisation and demodulation and a CRC scan.


At or above 12 dB, Top-1 passed 29/162 and Top-48 passed 148/162, a gain of 119 captures and +73.46 percentage points. All nine modulations met the 80% per-modulation threshold under Top-48; the lowest were 8PSK and MSK at 15/18 (83.33%). The gain is not uniform: 4-FSK moved from 0/18 to 16/18, and 2-FSK from 2/18 to 17/18. This is direct evidence that the highest-probability modulation is often not the one that yields the CRC-valid frame.

The cost is real. In the official artifact, the average capture latency rose from 111.88 ms for Top-1 to 1,505.64 ms for Top-48, while the average candidate evaluation cost was 69.4 ms. The candidate count was 324 for Top-1 versus 7,029 candidates evaluated for the beam. The search stops on a CRC-valid candidate; difficult captures spend more. The R3 batch fallback measured 284.7 s for 50 WAV files compared with 59.9 s for the legacy-only run. The trade-off is explicit and is why ASTRA offers a fast path and an evidence-beam fallback instead of pretending that both have the same cost.

[[FIG:r2_lat|figures/fig_r2_beam_latency.png|Average capture latency for Top-1 and Top-48. The beam trades latency for a much higher CRC recovery rate.|R2.4]]

Candidate rejection is part of the evidence. R3 reports candidates that failed synchronisation, had no sync word within Hamming tolerance, failed CRC, or were not selected. The report does not hide rejected candidates behind a single "failed" label. The full candidate trace is stored for R2 analysis and is available for difficult cases.

# Chapter 14 — Signal Recovery and Payload Validation

[[FIG:r2_crc_snr|figures/fig_r2_crc_vs_snr.png|R2 end-to-end CRC recovery vs SNR. The 80% acceptance line applies at SNR at or above 12 dB; the curve is from the official 324-capture artifact.|R2.3]]

Recovery begins with the surviving candidate's modulation and symbol rate. `SynchronizationEngine` corrects coarse/fine frequency offset, estimates timing, and evaluates phase variants; it can use a dense search fallback for failed PSK/QAM hypotheses. `DemodulationEngine` maps the equalised symbols to decisions and can produce phase-ambiguity variants. For the R2 benchmark, the recovered hard bits go to `scan_crc16_frames`, which searches for the sync word, reads the length, checks the CRC-16 and returns either a CRC-valid payload or an explicit failure. No unvalidated bits are published as a payload.

CRC is used as an **evidence gate**, not as a payload decoder. A CRC pass is accepted only when the scan finds a compatible frame; a failed frame search is `FRAME_NOT_FOUND`, a frame with a mismatching checksum is `CRC_FAIL`, and an unavailable calculation is `CRC_UNAVAILABLE`. The full CLI pipeline also contains interleaver and FEC modules, but the official R2 benchmark evaluates an uncoded CRC-16 framed waveform, so the 91.36% result must not be read as an FEC result. The report states which layers are active in which experiment.

The 50-signal R3 fallback study gives an honest example of partial recovery: R1 or R3 could show graphs and modulation/baud estimates for a capture that still did not validate a frame. A graph is not a recovered payload. Conversely, a CRC pass without an exact payload match would be reported as a false positive; the R2 artifact reports zero such events.


# Chapter 15 — CRC and Frame Structure

A cyclic redundancy check treats the protected message as a polynomial and divides it by a generator polynomial. The remainder is transmitted with the message. At the receiver, the same calculation is performed over the received protected bits; a zero remainder (or a matching remainder, depending on the convention) indicates no detected error. CRC detects accidental corruption but is not a cryptographic integrity proof. The project uses the standard CRC-16-CCITT profile in the benchmark frame. The exact protected bytes, initialisation, reflection and final XOR are implemented in `phase2/receiver/recovery_pipeline.py` and tested by the CRC diagnosis test; the test's clean QPSK case produced the same expected, received and calculated CRC for the known payload, and the broken case produced an explicit mismatch rather than a silent pass.

The `cap_0001` frame evidence is a concrete example: the recovered payload hex is `39574c4171386545` (ASCII `9WLAq8eE`), the CRC is `0xB33A`, the sync offset is bit 13 and the frame structure is SYNC 32 bits, LEN 8 bits, PAYLOAD 8 bytes, CRC-16 16 bits. The report and UI show the same structure. The toy CRC example in the original benchmark plan is deliberately separate from this implementation result; the report does not claim that the toy example is the deployed generator.

[[FIG:r2_crc_mod|figures/fig_r2_crc_per_modulation.png|CRC delivery at SNR at or above 12 dB by modulation, with the 80% acceptance line. All nine modulations passed in the official Top-48 run.|R2.3]]

# Chapter 16 — R1 Implementation and Evidence

[[FIG:r1_ui|screenshots/fig_r1_live_triage.png|Current R1 Live Triage screen after login, showing the declared source selector, Start/Pause/Stop/Reset controls, burst gate, queue and triage result panels. This is the implemented PySide6 workstation, not a web mock-up.|R1.1 / R1.2]]

R1.1: the source can be a declared recorded OTA stream, a local public-format recording, a public remote KiwiSDR stream, or a file selected by the analyst. The UI labels replay and live sources separately. No local RTL-SDR is attached; the honest scope is recorded OTA plus a remote public KiwiSDR receiver over the network. The reference experiment used three OTA streams (A: 433.92 MHz ISM, 192 kHz; B: POCSAG 2-FSK, 128 kHz; C: 410.85 MHz UHF telemetry, 43.75 kHz) and three live streams at 14.074, 10.000 and 15.000 MHz. The replay-speed ratios were 0.996–0.999 for the recorded streams; the live streams were received in real time.

[[FIG:r1_preset|screenshots/fig_r1_preset_triage.png|R1 with the bundled Preset A (cap_0001) running: the energy gate detects repeated bursts, the queue is populated, a triage result is shown and the global alert banner reports a burst triage. Voice and tour controls are visible in the header.|R1.2 / R1.3 / R5.2]]

R1.2: bursts are detected automatically and queued. The reference evidence records 22 bursts across six streams (A 6, B 2, C 10, live L1 2, L2 1, L3 1), 0 dropped, maximum queue depth 2, and ordered status history. Continuous POCSAG and HF captures expose the energy detector's assumptions; the report includes that limitation and the continuous-fallback rule. No manual crop is used in the reference experiment.

R1.3: for each burst the UI reports modulation, symbol rate, CFO and SNR. The R1 artifact reports 22/22 estimates within the 10 s SLA, with maximum capture-completion-to-triage 2,433.75 ms and maximum arrival-to-triage 8,347.71 ms. The latency reference is the burst's last sample, and the measurement includes queue wait, DSP, model inference, symbol-rate estimation and evidence assembly. The 22-burst measured maxima are far below 10 s. The deep R2 fallback is a different path and is not claimed as a 10 s fast-path result.

[[FIG:r1_bursts|figures/fig_r1_bursts.png|Auto-detected bursts by source: 22 total, zero dropped. The left four bars are recorded OTA/live sources in the reference run; the figure is generated from the R1 measurements artifact.|R1.2]]

R1.4: the reference evidence set includes at least three distinct real transmissions. The three remote KiwiSDR receptions differ in tuned frequency, capture window, sample count and first-sample SHA-256; the three recorded OTA streams are a separate category. This satisfies the requirement's intent to process real signals live, but the source is a public remote receiver, not a local low-cost SDR. The report marks that limitation in the requirement matrix and in the evidence index. The local capture is intentionally labelled as remote-network SDR so a reader cannot mistake it for hardware acquisition.


# Chapter 17 — R2 Blind Recovery Benchmark


The official R2 artifact is `run_id r2-official-20261219-151329-379f45`, generated from 324 signal captures and 18 OOD controls, seed 20261219. The dataset has nine modulation schemes, six SNR levels (0, 5, 10, 12, 15 and 20 dB), 4,096 complex samples per capture, eight-byte payloads and 120-bit framed packets. It uses 36 captures per modulation and 54 per SNR. Ground truth is stored separately; the receiver manifest contains no labels.

The R2.2 result is 201/216 = 93.06% fusion Top-1 at SNR at or above 10 dB; the accuracy-vs-SNR curve is shown in Figure `[[FIGNUM:r2_acc]]`. The per-model result at the same threshold is 200/216 = 92.59% for ResNet1D, 181/216 = 83.80% for the spectrogram CNN and 216/216 = 100% for fusion Top-3. Overall fusion Top-1 is 83.95% (272/324), Top-3 94.75% (307/324) and macro-F1 85.14%. The training/validation metadata is stored separately and is not used as an independent headline.


The R2.3 result is 148/162 = 91.36% overall CRC recovery at SNR at or above 12 dB. Per-modulation results are BPSK 18/18 (100%), QPSK 17/18 (94.44%), 8PSK 15/18 (83.33%), 2-FSK 17/18 (94.44%), 4-FSK 16/18 (88.89%), MSK 15/18 (83.33%), 16QAM 17/18 (94.44%), OOK 17/18 (94.44%) and 4-ASK 16/18 (88.89%). All nine meet the 80% target. Fourteen captures remain failures in the denominator; none is hidden.

The R2.4 result compares Top-1 only with Top-48 on identical captures, checkpoints, preprocessing and configuration: 29/162 = 17.90% versus 148/162 = 91.36%, a gain of +73.46 percentage points and about +410.34% relative improvement based on raw counts. The beam rescued 119 captures. Average capture latency was 111.88 ms for Top-1 and 1,505.64 ms for Top-48; the average candidate evaluation was 69.4 ms. The stored artifact reports a slightly rounded relative value of 410.39%; this report uses the raw-count value and states the source of the difference.

[[FIG:r2_topk2|figures/fig_r2_top1_topk_per_mod.png|Top-1 versus Top-48 CRC pass by modulation at SNR at or above 12 dB. The paired comparison is the core R2.4 evidence.|R2.4]]

The OOD result is 18/18 UNKNOWN and zero OOD CRC passes. The false-positive fields report zero CRC-pass-with-payload-mismatch and zero OOD CRC passes. The 14 failing signal captures are a limitation of the receiver search, not a change in the ground truth. The report uses the R2 artifact's exact values and does not use the older 315-capture saved demo numbers in any headline.

# Chapter 18 — R3 Analyst Reports and Explainability

[[FIG:r3_ui|screenshots/fig_r3_reports.png|R3 Reports after analyst sign-in: the real `cap_0001` verified capture, waveform, Welch PSD, SNR/OBW/CFO, captions and export controls.|R3.1]]

R3.1: the analyst report is produced by `phase2/reporting/report_generator.py` from real samples and candidate evidence. The report contains the spectrum/PSD, constellation, chosen modulation/baud/CFO/SNR, the winner and rejected candidates with reasons, frame regions and CRC status. HTML and PDF outputs exist in `docs/r3_demo/verified_capture/`; the R3 screen renders the same data from the loaded capture. The verified example is the R2 `cap_0001` capture, not a fabricated live payload.

R3.2: the verified payload is `39574c4171386545` (ASCII `9WLAq8eE`), with CRC `0xB33A`, sync at bit offset 13 and an 8-byte payload in a SYNC 32-bit / LEN 8-bit / PAYLOAD 64-bit / CRC-16 16-bit structure. The report and UI show ASCII and hex, received and calculated CRC, and the four segment cards. Unframed real captures honestly report `FRAME_NOT_FOUND` or `CRC_UNAVAILABLE`; no structure is invented.

[[FIG:r3_frame2|screenshots/fig_r3_frame_structure.png|R3 frame structure and payload view. The cards show the recovered SYNC/LEN/PAYLOAD/CRC segments and the accepted/rejected candidate evidence.|R3.2]]

R3.3: batch mode runs a folder of 50 captures and writes CSV, JSON and HTML summaries. Two datasets are reported separately. The real OTA 50-slice batch processes all 50 captures with no processing errors but 0 valid frames, because the slices are continuous unframed OTA; this is the honest result. The 50-signal blind GUI dataset (9 modulations, 8-byte payload, high-SNR subset, metadata separate) was used to test the R2 fallback: legacy-only 16/50, with fallback 42/50, 42/42 payloads exact, zero false positives, 26 fallback rescues and 16 legacy passes. The batch output is in `docs/exports/batch_50_r2fallback_20261220/`; the comparison is in `outputs/gui_test_50/comparison_r2fallback/`.

[[FIG:r3_fallback_mod|figures/fig_r3_fallback_before_after.png|R3 50-signal blind set: per-modulation CRC passes before and after the R2 Top-48 fallback. The test set and ground truth were unchanged.|R3.3]]

[[FIG:r3_fallback_total|figures/fig_r3_fallback_total.png|R3 batch pass count: 16/50 legacy-only versus 42/50 with the R2 fallback. All 42 passes had exact payloads.|R3.3]]

R3.4: SigMF export writes a cf32_le data file and a `.sigmf-meta` document with captures, annotations, SHA-512, `core:frequency` and custom `astra:*` recovery fields; the loader reopens the pair and returns the samples, sample rate and recovery metadata. The internal round-trip is verified; an independent third-party SigMF reader was not installed in the verification environment. The requirement matrix therefore marks this check as supported by stored evidence rather than fully independently verified. The live KiwiSDR report has real recordings and a valid report but no known payload; it is not used for R3.2.

[[TABLE:r3_evidence|R3 evidence artifacts and what each establishes.|R3.1–R3.4]]

| Artifact | Establishes |
|---|---|
| `docs/r3_demo/verified_capture/cap_0001_report.html` and `.pdf` | Real HTML/PDF report with spectrum, constellation, candidate reasons, payload and CRC |
| `docs/r3_demo/ui_r3_reports.png`, `ui_r3_frame_structure.png` | The analyst UI and frame/payload structure |
| `docs/r3_demo/batch_50_real/` and `docs/r3_demo/batch_50_output/` | 50 real OTA slices, 50 processed, 0 errors, 0 frames (unframed) |
| `docs/exports/batch_50_r2fallback_20261220/` | 50 blind GUI signals, 42/50 CRC pass with fallback, 42/42 exact, 0 false positives |
| `docs/r3_demo/live_capture/` | Real KiwiSDR 5 s capture and report; no payload claimed |
| `docs/r3_demo/R3_R2_FALLBACK.md` | Before/after fallback methodology and remaining eight failures |

# Chapter 19 — R4 Security and Access Control

[[FIG:login|screenshots/fig_login_english.png|Login-first application screen. Credentials are verified against the real R4 API; passwords are never displayed in the UI or stored in source.|R4.1]]

R4.1: the API supports two roles, analyst and admin. Authentication is `POST /auth/login`; successful credentials issue a short-lived JWT. Authorization is enforced at API routes and at the desktop actions. The permission matrix is concrete: analyst may capture, upload, analyze, generate reports, run benchmarks and view assigned payloads; analyst may not manage users, configure all SDRs, view audit logs or modify audit history. Admin may manage users, configure SDRs and view audit logs; capture/analyze/report actions are "assigned" for resource scope; admin may not modify audit history. The GUI hides admin cards for an analyst and shows a real 403 banner when the audit endpoint is called.

[[FIG:r4_analyst|screenshots/fig_r4_analyst.png|R4 as analyst: active JWT session, resource access selector and the real 403 banner for the admin-only audit view. Admin cards are hidden.|R4.1 / R4.4]]

R4.2: Pydantic models validate inputs; path traversal attempts return 422; the login limiter returns 429; malformed requests do not crash the desktop. The real rate-limit probe is exercised by `Test Rate Limit (429)`. The UI displays the HTTP 429 result in the global alert banner; the audit log records the failed login attempts. The API keeps the app responsive and does not echo secrets in errors.

[[FIG:r4_rate|screenshots/fig_r4_rate_limit.png|R4 after a real rate-limit probe: the alert says the rate limit is exceeded; the audit rows show real login attempts and outcomes. No credentials are shown.|R4.2]]

R4.3: passwords are hashed with bcrypt; the JWT secret, bootstrap passwords and capture/export configuration come from `.env`, which is gitignored. Login and user responses omit password fields. The analyze endpoint omits payload fields; the audit logger redacts sensitive keys. R3 payload display and exports are gated by analyst/admin sign-in. The app starts on the login screen, so the reference views are not anonymously accessible.

[[FIG:r4_admin|screenshots/fig_r4_admin.png|R4 as admin: active session, admin dashboard, user table with roles and assigned projects, and admin-only audit area.|R4.1 / R4.4]]

[[FIG:r4_audit|screenshots/fig_r4_audit.png|Admin audit view with real rows: UTC time, user, role, action, resource and outcome. The permission matrix is shown below.|R4.4]]

R4.4: the audit log is append-only JSONL and records critical actions with user, UTC time, action, resource and status. The admin view shows actual audited actions, including LOGIN_SUCCESS, USER_LIST, AUDIT_VIEW and failed logins; the analyst view returns 403. The audit logs exclude payloads and secrets. The screenshot is from the real API state after the in-process login and rate-limit probe.

[[TABLE:r4_matrix|R4 permission matrix implemented in `astra_gui/src/core/rbac.py` (allow, assigned, limited, deny).|R4.1]]

| Action | Analyst | Admin |
|---|---|---|
| capture_rf | allow | assigned |
| upload_captures | allow | allow |
| analyze_rf | allow | assigned |
| view_payload | assigned | assigned |
| generate_reports | allow | assigned |
| run_benchmarks | allow | allow |
| manage_users | deny | allow |
| configure_sdr | limited | allow |
| view_audit_logs | deny | allow |
| modify_audit_history | deny | deny |

# Chapter 20 — R5 Multilingual Support and Accessibility

[[FIG:r5_te|screenshots/fig_r1_telugu.png|R1 in Telugu after a live language switch. Navigation, headings, controls, status and plot captions refresh without losing session state.|R5.1]]

R5.1: the translation catalogs are `astra_gui/i18n/en.json`, `te.json` and `hi.json`; the manager is `astra_gui/src/core/i18n.py`. The switch is persistent in `.astra_r5_state.json`. The login screen, R1–R4 reference screens, table headers, combos, status badges, alerts and onboarding are translated. The legacy advanced Workstation canvas remains English; it is an extra compatibility screen outside the R5 reference screens. That is a named partial scope, not a hidden claim of complete localisation. The language labels and login error states are refreshed through the same manager.

**Localisation sample — Telugu:** లైవ్ ట్రయాజ్, రిపోర్ట్స్, యాక్సెస్ లాగ్, సైన్ ఇన్. **Hindi:** लाइव ट्रायाज, रिपोर्ट्स, एक्सेस लॉग, साइन इन. The document embeds a Devanagari/Telugu-capable font for these samples so the PDF supports the same scripts as the application.

[[FIG:r5_hi|screenshots/fig_r1_hindi.png|R1 in Hindi after the same live switch. The header shows the active language state and the voice/tour controls.|R5.1]]

[[FIG:login_te|screenshots/fig_login_telugu.png|Login screen in Telugu, including translated field labels, placeholders and the password visibility label. This is part of the current screen set and is localised.|R5.1]]

R5.2: the alert banner uses a success check, warning exclamation and error cross with green/amber/red semantics. The header has a Voice control. The VoiceService uses native Qt text-to-speech when voices are installed and otherwise falls back to the Windows SAPI voice with a romanised speech string plus a short chime. The environment has only en-US SAPI voices, so native Telugu/Hindi pronunciation is not available; the fallback is reported, not described as native speech. The R1 preset screenshot shows the banner and the Voice ON header control. The alert is also designed to be readable without sound.

[[FIG:r5_onboard|screenshots/fig_onboarding_telugu.png|Replayable onboarding, step 1 of 5, in Telugu. The same five-step structure is available in English and Hindi and is replayable from the header Tour control.|R5.4]]

R5.3: at 360 px the header collapses, the top nav becomes a fixed bottom R1–R4 bar, pair panels stack, wide tables become key-value cards and tap targets are at least 44 px. The internal desktop audit `scripts/audit_r5_accessibility.py` runs 18 checks and reports 100/100 with 0 critical issues: login fits 360 px, no horizontal scroll on R1–R4, contrast 4.76–13.77:1, all buttons have accessible names, mobile cards active, bottom nav visible, buttons not undersized, language switches work. Lighthouse is a web tool and cannot be run on this native PySide6 UI; no official Accessibility Scanner result is claimed. The report labels this as supported by the internal desktop-equivalent audit.

[[FIG:r5_360|screenshots/fig_r1_telugu_360.png|Telugu R1 at 360 logical pixels: compact header, language and voice controls, wrapped controls, bottom R1–R4 navigation and card layout. The captured image is 450x925 physical pixels at the host scale, corresponding to 360x740 logical pixels.|R5.3]]

R5.4: the onboarding is exactly five steps, auto-shows on first normal launch when the saved flag is absent, can be skipped, finished or replayed, and persists completion in `.astra_r5_state.json`. Offscreen automation suppresses auto-show; the screenshot was produced by reopening the tour. The five steps cover sources/triage, benchmark/recovery, reports/batch, security/roles and language/voice/360. The wording is translated in the three catalogs. The R5 tests exercise exactly five titles, step label, finish text, persistence and replay.


# Chapter 21 — Non-Functional Requirements

[[FIG:nfr_perf|figures/fig_nfr_performance.png|NFR.1 measured full analysis of a one-second, 1 MS/s capture on CPU: 22.69 s against a 30 s target. The earlier 19.69 s local measurement is a second run and is not substituted for the current verification figure.|NFR.1]]

NFR.1: the verification run used 1,000,000 complex samples at 1 MS/s, CPU execution, and measured 22.69 s analysis wall time, with a CRC-verified QPSK result and symbol rate about 49,997 Hz. The earlier local perf run measured 19.69 s; both are under 30 s. The command is `.venv\Scripts\python.exe scripts\perf_r5_1msps.py`; the capture generation and analysis are separated in the output. The 22.69 s is the verification-run figure used in the audit. The hardware is the build laptop, not a claimed server or cloud instance.

NFR.2: the release suite collects 92 tests. The full run at the parent code commit 33a83dc passed **91/91** in 20m09s (0 failed, 0 skipped, 27 warnings). The final tag 6abe55b adds one R5 test and the R3 estimated-label change; the new R5 test passed (9 R5 tests) and the 92-test suite was collected, but a complete 92-test rerun was not finished before this report. With `coverage.py`, the Phase-2 production package (excluding tests) is **75.18%** statement coverage; the GUI source is **27.77%** and is reported separately, not used to meet the backend target. The Phase-2 backend threshold of 60% is met. The new R2 fallback module was added late and has lower module coverage than the older core; that is a residual test gap. The coverage JSON and the verification summary are in `verification/`. A single command runs the suite; the repository's `pytest` configuration includes `tests` and `astra_gui/tests`, while the full audit command explicitly adds `phase2/tests`.

[[FIG:nfr_cov|figures/fig_nfr_coverage.png|NFR.2 coverage: Phase-2 production backend 75.18% against the 60% target; GUI source 27.77% separately disclosed.|NFR.2]]

NFR.3: named integration tests include `astra_gui/tests/test_gui_stage_integration.py::test_30_full_stage_1_to_15_integration_demo` and the real API/UI flow `astra_gui/tests/test_r1_r4_ui.py::test_r4_rbac_403_429_and_audit`. The former exercises the application and pipeline integration; the latter logs in, triggers real 403/429/audit behavior and verifies the GUI state. Both passed in the full 91-test run at 33a83dc; the final tag adds one R5 test, which passed separately. The R3 report/SigMF and R1 streaming tests are additional end-to-end checks.

NFR.4: the supported environment is Windows with Python 3.10.11, a `.venv`, and `requirements.txt`. `start_astra_r5.cmd` is a one-command wrapper that invokes `start_astra_r5.ps1` with execution policy bypass; it creates the virtual environment and installs requirements if missing, validates the `.env`, and launches `.venv\Scripts\python.exe -m astra_gui.main`. The README documents run, test, coverage and environment steps. The system-health preflight reported PASSED; the dependency check reported one advisory: `reportlab 4.2.5 requires chardet, which is not installed` in the current hosted environment. A clean-profile install was not separately executed in the verification run; this is recorded as a remaining setup limitation. The release repository also includes a headless `Dockerfile`, `docker-compose.yml` smoke/health/security services and a GitHub Actions workflow. Those definitions support a one-command CI/smoke setup on Linux, but they were not independently executed for this report; the local Windows one-command path is the verified setup evidence. No secrets are stored in the repository; `.env` is gitignored and `.env.example` contains placeholders.

# Chapter 22 — Complete End-to-End Case Studies


**Case study A — real radio transmission.** The R1 reference run processes three recorded OTA streams and three live remote KiwiSDR streams. The recorded sources have declared frequencies, sample rates and durations in the R1 artifact; the live sources were tuned at 14.074, 10.000 and 15.000 MHz and captured in real time. The streaming path produced 22 bursts and triaged all 22; the maximum capture-completion-to-triage latency was 2,433.75 ms. The live sources are remote public KiwiSDR, not a local SDR. Content-level protocol decoding was not claimed: the goal is detection, estimates and evidence, not an assertion that a particular FT8 callsign or time code was read.

**Case study B — successful framed recovery.** The verified `cap_0001` capture is a QPSK framed signal with symbol rate about 9,617.14 Bd. The analysis produced byte offset 13 for the sync, a payload `39574c4171386545`, ASCII `9WLAq8eE`, and CRC `0xB33A`; the R3 report and UI show the SYNC 32-bit, LEN 8-bit, PAYLOAD 64-bit and CRC-16 segments. The frame is a synthetic benchmark capture, not a real OTA transmission; its value is that the CRC and payload are independently known and the report can be inspected. The R3 HTML/PDF and SigMF outputs are stored in `docs/r3_demo/verified_capture/`.

**Case study C — partial or failed recovery.** The 50-signal GUI blind set provides a controlled failure case. With the legacy fast path, only 16/50 passed. With the R2 Top-48 fallback, 42/50 passed and all 42 payloads were exact; the remaining eight were `FRAME_NOT_FOUND` (sig_011, sig_013, sig_015, sig_023, sig_031, sig_042, sig_044 and sig_050). A 20 dB QPSK capture such as `sig_011` can fail because the receiver's candidate search finds the wrong symbol rate/timing, even though another candidate set may contain the correct one. This case is reported honestly; the eight captures stay in the denominator and no failed capture is relabelled as a pass.

# Chapter 23 — Software Engineering and Reproducibility

The repository is a modular monolith. The core packages are `astra_*` (synthetic generation, modulation, symbol rate, candidate engine, synchronisation, demodulation, interleaver, FEC, validation, bitstream intelligence, explainability), `phase2/` (streaming, triage, recovery, reporting, security, API, mentor-demo orchestration) and `astra_gui/` (PySide6 application, widgets, theme, core services and i18n). Entry points are `astra_gui.main` for the workstation, `astra_cli.analyze` for headless analysis and `phase2.api:app` for the ASGI application. The R4 UI uses the app in-process; a Uvicorn server is possible but not required for the desktop demo.

State is intentionally local: in-memory session/state objects, JSON and JSONL artifacts under `docs/` and `outputs/`, and model files under `models/`/`checkpoints/`. The repository's `.env` is gitignored and `.env.example` documents required names. The checkpoint manifest records SHA-256 hashes; the R2 artifact records dataset and checkpoint hashes. Background work is done with Qt threads/queues for R1 and an R3 batch worker; the R4 API warm-up is a daemon thread. Exceptions are caught at worker boundaries and shown in status banners; the process does not silently swallow a failed recovery. The report distinguishes errors (`CRC_UNAVAILABLE`) from honest frame failure (`FRAME_NOT_FOUND`) and from a checksum failure (`CRC_FAIL`).

The complete verification command is:

```
.\.venv\Scripts\python.exe -m pytest tests astra_gui/tests phase2/tests -q
.\.venv\Scripts\python.exe scripts\audit_r5_accessibility.py
.\.venv\Scripts\python.exe scripts\perf_r5_1msps.py
```

The performance script and the audit are independent of the unit suite. The R2 benchmark runner and R1 evidence runner have their own reproducible commands. The 50-signal generator is `scripts/generate_gui_test_50.py`; the comparison is `scripts/compare_gui_test_results.py`. The release snapshot for this report is Git commit `33a83dc`, tagged `phase2-final`. The repository also provides `.github/workflows/ci.yml`, a `Dockerfile` and `docker-compose.yml` for hosted smoke/health/security checks; those hosted/Docker executions were not independently rerun here. No model retraining or checkpoint replacement was done for the documentation.

# Chapter 24 — Requirement Traceability Matrix

The official rubric has 24 technical acceptance checks. The matrix is split into two tables for legibility: implementation/test and evidence/status. The page references are generated from the final PDF; video timestamps are explicitly pending because the final 4–6 minute demo video was not available for timestamping. Each figure/page reference is to the figure in this report, and the root `EVIDENCE.md` contains the complete requirement-to-file mapping.

[[TABLE:matrix_a|Requirement traceability A: acceptance check, implementation source and verification procedure.|All 24]]

| ID | Official acceptance check (abridged) | Implementation source | Test / verification procedure |
|---|---|---|---|
| R1.1 | Low-cost SDR or declared recorded OTA feeds ASTRA in near real time | `astra_gui/src/widgets/r1_triage_tab.py`; `phase2/sources/kiwisdr_client.py`; `phase2/sources/ota_sigmf_source.py` | R1 evidence runner; three OTA replays and three live KiwiSDR streams; replay pacing; source labels |
| R1.2 | Bursts detected automatically and queued without manual cropping | `phase2/streaming/burst_queue.py`; `r1_triage_tab.py` | `phase2/tests/test_r1_streaming_triage.py::test_ring_buffer_and_streaming_burst_detector_no_manual_crop`; R1 artifact 22 bursts |
| R1.3 | Modulation, symbol rate, CFO, SNR within 10 s | `r1_triage_tab.py`; `phase2/triage/rapid_triage.py`; `phase2/mentor_demo/r1_engine.py` | R1 evidence timing; 22/22 under 10 s; max capture-to-triage 2,433.75 ms |
| R1.4 | At least three different real transmissions processed live | `phase2/sources/kiwisdr_client.py`; `phase2/mentor_demo/r1_engine.py` | R1 live transmission artifact; L1/L2/L3 distinct frequencies, windows, hashes; recorded A/B/C separate |
| R2.1 | ≥300 synthetic impaired captures, 8+ modulations, 0–20 dB, fixed seed, separate GT | `phase2/mentor_demo/r2_benchmark.py`; `outputs/mentor_demo/r2_benchmark_official.json` | R2 official artifact; 324 + 18 OOD; 9 modulations; six SNR levels; seed 20261219; dataset hash |
| R2.2 | Modulation accuracy ≥90% at SNR ≥10 dB with vs-SNR curve | `astra_fusion`; `r2_benchmark.py`; `astra_cli/analyze.py` | R2 artifact classification; fusion 201/216 = 93.06%; curve; ResNet1D/CNN comparison |
| R2.3 | End-to-end CRC pass per modulation ≥80% at SNR ≥12 dB | `phase2/mentor_demo/r2_benchmark.py`; `phase2/receiver/recovery_pipeline.py` | R2 artifact recovery; Top-48 148/162; 9/9 modulation thresholds; OOD 0 false passes |
| R2.4 | Top-K compared with Top-1; report improvement | `r2_benchmark.py`; `eval`/artifact | Same-capture Top-1 vs Top-48: 29/162 vs 148/162; +73.46 pp; 119 rescued |
| R3.1 | Each capture exports report with spectrum, constellation, chosen parameters, rejection reasons | `phase2/reporting/report_generator.py`; `r3_reports_tab.py` | `test_r3_report_html_pdf_and_sigmf_roundtrip`; real `cap_0001` HTML/PDF; UI screenshot |
| R3.2 | Recovered payloads with detected SYNC/HEADER/PAYLOAD/CRC structure | `report_generator.py`; `bitstream_transformer`; `r3_reports_tab.py` | `cap_0001` payload/CRC; frame regions; R3 UI; no fabricated regions |
| R3.3 | Batch mode processes 50 captures and produces a summary table | `phase2/reporting/batch_runner.py`; `r3_reports_tab.py` | `test_r3_batch_50_captures`; real OTA 50-slice batch; 50-signal GUI fallback batch 42/50 |
| R3.4 | Results save in SigMF-compatible metadata, reopenable | `phase2/reporting/sigmf_export.py`; `test_r3_reporting.py` | Internal `export_sigmf`/`load_sigmf` round-trip; no second-party reader installed |
| R4.1 | Login with analyst/admin; role checks and 403 | `phase2/security/auth.py`; `phase2/api/server.py`; `rbac.py`; `r4_access_tab.py` | `test_r4_security.py::test_r4_rbac_403_validation_and_audit`; GUI test; screenshots |
| R4.2 | Inputs validated; endpoints rate-limited 429; errors do not crash | `phase2/api/server.py`; `phase2/security/rate_limit.py`; `r4_access_tab.py` | 422 path traversal; 429 login limiter; `test_r4_rbac_403_validation_and_audit`; GUI test |
| R4.3 | Capture/payload protected; passwords hashed; secrets in .env; sensitive fields omitted | `phase2/security/auth.py`; `phase2/api/server.py`; `r4_access_tab.py`; `.env.example` | bcrypt/JWT tests; response field checks; payload gating; audit redaction |
| R4.4 | Critical actions in audit log with user/time/action; admin-only | `phase2/security/audit_log.py`; `phase2/api/server.py`; `r4_access_tab.py` | Admin view; real JSONL audit; analyst 403 |
| R5.1 | All desktop screens in EN/TE/HI with a switch | `astra_gui/i18n/*.json`; `astra_gui/src/core/i18n.py`; `login_screen.py`; `r1_triage_tab.py` etc. | Language switch tests; login/R1–R4 screenshots; legacy Workstation remains English |
| R5.2 | Alerts clear without reading: icons, colours, buzzer/voice | `main_window.py`; `astra_gui/src/core/voice.py`; alert banner | R5 test; visible banner and Voice control; SAPI fallback verified; native te/hi voice unavailable |
| R5.3 | 360 px without horizontal scrolling; Lighthouse/Scanner ≥90 or no critical issues | `main_window.py`; `mobile_table.py`; `theme_manager.py`; responsive helpers | `scripts/audit_r5_accessibility.py`; 18/18, 100/100; no official web Lighthouse on native desktop |
| R5.4 | First-run onboarding at most 5 steps, replayable | `astra_gui/src/widgets/onboarding_dialog.py`; `main_window.py` | R5 tests; screenshot; first-run/replay persistence |
| NFR.1 | 1 s at 1 MS/s fully analysed under 30 s on CPU | `scripts/perf_r5_1msps.py`; `astra_cli/analyze.py` | Verification run 22.69 s; earlier 19.69 s; CRC_PASS; 1,000,000 samples |
| NFR.2 | Automated tests cover Phase-2 code ≥60% and run with one command | `tests/`, `astra_gui/tests/`, `phase2/tests/`; `coverage.ini` | 91/91 full run at 33a83dc; 92 tests collected at 6abe55b; added R5 test passes; Phase-2 production 75.18%; GUI 27.77% separately |
| NFR.3 | At least one end-to-end/integration main-flow test | `test_gui_stage_integration.py`; `test_r1_r4_ui.py`; `test_r3_reporting.py` | `test_30_full_stage_1_to_15_integration_demo`; R4 login/403/429 GUI; 92 passed |
| NFR.4 | One-command setup and README with run/env/test commands | `start_astra_r5.cmd`; `start_astra_r5.ps1`; `README.md`; `requirements.txt`; `.env.example` | Setup/install health check; start-script test; README review; dependency advisory chardet recorded |

[[PAGEBREAK]]
[[TABLE:matrix_b|Requirement traceability B: actual result, evidence artifact, figure/page and status. Video timestamps are pending until the final 4–6 minute video is produced.|All 24]]

| ID | Actual measured result | Evidence artifact | Figure/page | Video | Status |
|---|---|---|---|---|---|
| R1.1 | 3 OTA replays (192/128/43.75 kHz) + 3 live KiwiSDR streams; no local RTL-SDR | `outputs/mentor_demo/r1_measurements.json`; `docs/mentor_demo/R1_EVIDENCE.md` | [[FIGNUM:r1_ui]] / p. [[PAGE:Chapter 16 — R1 Implementation and Evidence]] | Pending | VERIFIED (remote SDR limitation) |
| R1.2 | 22 detected, 22 queued, 0 dropped, max queue depth 2 | R1 artifact; waveform figure | [[FIGNUM:r1_bursts]] / p. [[PAGE:Chapter 16 — R1 Implementation and Evidence]] | Pending | VERIFIED |
| R1.3 | 22/22 within 10 s; max 2,433.75 ms capture→triage; mean 1,129.36 ms | `r1_measurements.json`; latency sheet | [[FIGNUM:r1_latency]] / p. [[PAGE:Chapter 16 — R1 Implementation and Evidence]] | Pending | VERIFIED |
| R1.4 | 3 live remote KiwiSDR transmissions; 3 recorded OTA replays separate | R1 live transmission artifact | [[FIGNUM:r1_waveforms]] / p. [[PAGE:Chapter 16 — R1 Implementation and Evidence]] | Pending | VERIFIED (remote) |
| R2.1 | 324 + 18 OOD; 9 modulations; 0–20 dB; seed 20261219; GT separate | `outputs/mentor_demo/r2_benchmark_official.json`; hash | [[FIGNUM:r2_dataset]] / p. [[PAGE:Chapter 12 — Datasets and Experimental Methodology]] | Pending | VERIFIED |
| R2.2 | Fusion 93.06% ≥10 dB; Top-3 100%; ResNet1D 92.59%; CNN 83.80% | R2 artifact `classification` | [[FIGNUM:r2_acc]] / p. [[PAGE:Chapter 17 — R2 Blind Recovery Benchmark]] | Pending | VERIFIED |
| R2.3 | Top-48 148/162 = 91.36% ≥12 dB; 9/9 modulations ≥80%; 0 false positives | R2 artifact `recovery` | [[FIGNUM:r2_crc_mod]] / p. [[PAGE:Chapter 17 — R2 Blind Recovery Benchmark]] | Pending | VERIFIED |
| R2.4 | Top-1 29/162 vs Top-48 148/162; +73.46 pp; 119 rescued; K=48 | R2 artifact `topk` | [[FIGNUM:r2_topk2]] / p. [[PAGE:Chapter 17 — R2 Blind Recovery Benchmark]] | Pending | VERIFIED |
| R3.1 | HTML/PDF report produced from real `cap_0001`; plots, parameters, rejection reasons | `docs/r3_demo/verified_capture/cap_0001_report.*` | [[FIGNUM:r3_ui]] / p. [[PAGE:Chapter 18 — R3 Analyst Reports and Explainability]] | Pending | VERIFIED |
| R3.2 | Payload `39574c4171386545`, CRC `0xB33A`, SYNC at bit 13; 8-byte payload | R3 verified capture; UI | [[FIGNUM:r3_frame2]] / p. [[PAGE:Chapter 18 — R3 Analyst Reports and Explainability]] | Pending | VERIFIED |
| R3.3 | 50 OTA slices processed 0 errors, 0 frames; same-size GUI set 16→42 CRC with fallback | `docs/r3_demo/batch_50_output`; `docs/exports/batch_50_r2fallback_20261220` | [[FIGNUM:r3_fallback_total]] / p. [[PAGE:Chapter 18 — R3 Analyst Reports and Explainability]] | Pending | VERIFIED |
| R3.4 | SigMF cf32_le + metadata; internal round-trip at 4096 samples / 192 kHz | `phase2/reporting/sigmf_export.py`; tests | — / p. [[PAGE:Chapter 18 — R3 Analyst Reports and Explainability]] | Pending | SUPPORTED BY STORED EVIDENCE |
| R4.1 | Analyst 403 on admin/audit endpoints; admin 200; GUI role state | R4 tests; analyst/admin screenshots | [[FIGNUM:r4_analyst]] / p. [[PAGE:Chapter 19 — R4 Security and Access Control]] | Pending | VERIFIED |
| R4.2 | 422 path traversal; 429 login limiter; GUI survives | `test_r4_security.py`; rate-limit screenshot | [[FIGNUM:r4_rate]] / p. [[PAGE:Chapter 19 — R4 Security and Access Control]] | Pending | VERIFIED |
| R4.3 | bcrypt/JWT; secrets `.env`; response fields redacted; payload gated | R4 tests; audit; code | [[FIGNUM:login]] / p. [[PAGE:Chapter 19 — R4 Security and Access Control]] | Pending | VERIFIED |
| R4.4 | Audit rows with user/UTC time/action/status; admin-only | `docs/r4_demo/audit_log.jsonl`; UI | [[FIGNUM:r4_audit]] / p. [[PAGE:Chapter 19 — R4 Security and Access Control]] | Pending | VERIFIED |
| R5.1 | EN/TE/HI login and R1–R4; legacy Workstation English | `astra_gui/i18n`; screenshots | [[FIGNUM:r5_te]] / p. [[PAGE:Chapter 20 — R5 Multilingual Support and Accessibility]] | Pending | PARTIAL |
| R5.2 | Visual icon/colour banner; Voice control; native te/hi voice unavailable; SAPI fallback | `voice.py`; R5 screenshot | [[FIGNUM:r1_preset]] / p. [[PAGE:Chapter 20 — R5 Multilingual Support and Accessibility]] | Pending | SUPPORTED BY STORED EVIDENCE |
| R5.3 | 360 px: 18/18 checks, 100/100, 0 critical; no horizontal scroll | `docs/r5_demo/accessibility_audit.txt` | [[FIGNUM:r5_360]] / p. [[PAGE:Chapter 20 — R5 Multilingual Support and Accessibility]] | Pending | SUPPORTED BY STORED EVIDENCE |
| R5.4 | Five-step tour, auto-show/replay, persistence; tests | `test_r5_i18n_accessibility.py`; onboarding screenshot | [[FIGNUM:r5_onboard]] / p. [[PAGE:Chapter 20 — R5 Multilingual Support and Accessibility]] | Pending | VERIFIED |
| NFR.1 | 1 MS/s, 1,000,000 samples, CPU, 22.69 s | `verification/run_20261220_113623/cpu_performance.txt`; perf plot | [[FIGNUM:nfr_perf]] / p. [[PAGE:Chapter 21 — Non-Functional Requirements]] | Pending | VERIFIED |
| NFR.2 | 91/91 full run at 33a83dc; 92 tests collected at 6abe55b; added R5 test passes; Phase-2 production 75.18%; GUI 27.77% | `verification/release_coverage.json`; test log | [[FIGNUM:nfr_cov]] / p. [[PAGE:Chapter 21 — Non-Functional Requirements]] | Pending | VERIFIED |
| NFR.3 | Named integration tests passed in the full 91-test run; final R5 test passes separately | `test_gui_stage_integration.py`; `test_r1_r4_ui.py` | — / p. [[PAGE:Chapter 21 — Non-Functional Requirements]] | Pending | VERIFIED |
| NFR.4 | Start script + README; health preflight PASS; dependency advisory recorded | `start_astra_r5.cmd`; `README.md`; verification logs | — / p. [[PAGE:Chapter 21 — Non-Functional Requirements]] | Pending | VERIFIED (clean-profile limitation) |

# Chapter 25 — Limitations and Future Scope

The limitations are part of the result. No local RTL-SDR or USB SDR is attached, so R1 uses declared recorded OTA plus remote public KiwiSDR streams; the live source is network-received and not local hardware. The KiwiSDR host availability is external. R1 triage estimates are not accuracy claims for real signals, because real OTA/live captures have no reference modulation labels; classification accuracy is measured only in R2.

The R2 benchmark is synthetic and therefore controlled; it is not a claim about every real channel. The clean-QPSK CRC diagnosis example is synthetic, while the live capture at 14.074 MHz produced no known payload. The low-SNR regime, multipath, frequency-selective channels and out-of-distribution signals remain hard; the OOD controls were all correctly predicted UNKNOWN but that does not prove universal rejection. The receiver still has failing captures at 12–20 dB (14 of 162 in the official R2 run and 8 of 50 in the later GUI set). A 20 dB QPSK example failed when the candidate search did not find the true timing/baud; that limitation is about search and synchronisation, not CRC arithmetic.

The R3 50-slice OTA batch contains no ASTRA frames, so its honest CRC result is 0/50; the 50-signal synthetic GUI set is a separate study. The SigMF pair passes internal round-trip; a second-party reader was not installed. The R2 fallback takes about 4.7 minutes for 50 GUI signals versus 60 s for the fast path; the gain in passes has a real latency cost.

R5 is not uniform. The login screen and R1–R4 reference screens are localised; the legacy advanced Workstation canvas is English-only and is reported as a gap. Native Telugu/Hindi speech voices are not installed on the host; the fallback uses romanised strings with SDR/SAPI and a chime. The 360 px audit is a custom desktop-equivalent audit, not a browser Lighthouse/Scanner score; no official third-party accessibility scan was run. The R5.3 result should be read as "no critical issues under the internal 18-check audit", not as an official web score.

The R4 API uses JWT in memory and local JSON/JSONL state; this is appropriate for a local demonstration but not a hardened production identity system. The rate limiter is process-local, not distributed. A production deployment would need a secrets manager, persistent database, external identity review and a threat model. The test suite covers 75.18% of Phase-2 production statements; the new R2 fallback module is less covered and should have dedicated tests.

Future work should add: a local RTL-SDR/USB-SDR adapter with the same receive-only controls; a second independent SigMF reader and decoder; more low-SNR and real-world labelled captures; a dedicated deep-recovery test suite; a fully localised legacy Workstation; native te/hi TTS voices; an official WCAG/Lighthouse-equivalent accessibility audit; a clean-machine installer and packaged build; and additional FEC/interleaver profiles validated on framed data. These are future capabilities, not current claims.

# Chapter 26 — Responsible Use

ASTRA is receive-only. It does not transmit on licensed bands and does not include a transmitter path. The recorded OTA examples are public research/educational recordings with provenance in the R1 manifest; the live examples are public remote KiwiSDR receptions; the synthetic captures are team-generated. Users must only capture signals they are authorised to receive and must follow local radio and privacy law. The application minimises data: R2/R3 artifacts store the evidence needed for validation, payload display is gated, and the audit log excludes payloads and secrets. The documentation itself avoids team names, member names, institution names, personal paths and secrets; the PDF metadata uses the official team code. No authorisation to intercept private communications or to decrypt encrypted payloads is claimed. AI-assisted development was used as a coding aid; the team remains responsible for the implementation, measurements and claims.

# Chapter 27 — Conclusion

ASTRA turns a stream of complex samples into an auditable chain of evidence: burst detection, modulation and baud hypotheses, synchronisation, demodulation, CRC validation, payload extraction, analyst reports and secure access. The measured results support the central engineering decision: a Top-48 evidence beam raised blind CRC recovery at SNR at or above 12 dB from 17.90% (29/162) to 91.36% (148/162), with exact payloads on every pass and zero false positives. The R1 fast path triaged 22 real bursts within 10 s (max 2,433.75 ms), R3 produced reports and SigMF exports, R4 enforced real roles/rate limits/audit, R5 delivered localisation, voice/visual alerts, 360 px responsiveness and a five-step tour, and the non-functional work delivered a 22.69 s CPU analysis of a one-second 1 MS/s capture, 91-test full run plus final R5 test, 75.18% Phase-2 production coverage and a one-command launcher.

The work is not complete in every sense. The legacy Workstation remains English-only; the host has no native te/hi voice; the accessibility audit is internal rather than third-party; the SigMF reader is the project's own; R1 uses remote public SDR rather than local hardware; and eight of 50 blind GUI signals still fail after the fallback. These limitations are stated in the report and in the evidence index. Within the limits of the available time, hardware and permissions, the implementation and evidence provide a defensible Phase-2 submission rather than an overclaimed demonstration.

# Chapter 28 — Glossary and References

[[TABLE:glossary|Selected terminology used in this report.|Reference]]

| Term | Meaning in ASTRA |
|---|---|
| AWGN | Additive white Gaussian noise used in synthetic channel impairment tests |
| Baud / symbol rate | Symbols per second; `SPS = Fs / Rs` |
| CFO | Carrier frequency offset between receiver tune and signal centre |
| CRC-16-CCITT | Cyclic redundancy check used to validate the benchmark frame |
| Evidence beam | Bounded set of modulation × baud hypotheses evaluated through sync/demod/CRC |
| FEC | Forward error correction; modules exist, official R2 frame path is uncoded |
| Fusion | Calibrated combination of 1D and 2D classifier probabilities |
| Ground truth (GT) | Reference labels/payload held separately from the blind inputs |
| IQ | In-phase and quadrature complex samples |
| JWT | JSON Web Token used by R4 for authenticated sessions |
| LLR | Log-likelihood ratio for soft bit evidence |
| OOD | Out-of-distribution control, e.g. noise, CW or chirp |
| RBAC | Role-based access control; analyst and admin roles |
| SigMF | Signal Metadata Format used for portable recordings/metadata |
| SPS | Samples per symbol |
| Top-1 / Top-K | First candidate only versus a bounded beam of candidates |
| TTS | Text-to-speech; native voice or SAPI fallback |
| UAC / Windows voice | Host text-to-speech voice availability can limit te/hi audio |

**References (selected official and academic sources):**

1. J. G. Proakis and M. Salehi, *Digital Communications*, 5th ed., McGraw-Hill, 2008.
2. S. Haykin, *Communication Systems*, 4th ed., Wiley, 2001.
3. K. He, X. Zhang, S. Ren and J. Sun, "Deep Residual Learning for Image Recognition," *CVPR*, 2016, doi:10.1109/CVPR.2016.90.
4. T. J. O'Shea, J. Corgan and T. C. Clancy, "Convolutional Radio Modulation Recognition Networks," *EANN*, 2016, arXiv:1602.04105.
5. T. Chen and C. Guestrin, "XGBoost: A Scalable Tree Boosting System," *KDD*, 2016, doi:10.1145/2939672.2939785.
6. W. W. Peterson and D. T. Brown, "Cyclic Codes for Error Detection," *Proceedings of the IRE*, 1961, doi:10.1109/JRPROC.1961.287814.
7. M. Jones, J. Bradley and N. Sakimura, "JSON Web Token (JWT)," RFC 7519, IETF, 2015.
8. SigMF project, *SigMF: Signal Metadata Format Specification*, https://sigmf.org/.
9. FastAPI documentation, https://fastapi.tiangolo.com/.
10. PySide6 documentation, https://doc.qt.io/qtforpython-6/.
11. GNU Radio project, https://www.gnuradio.org/.
12. XGBoost documentation, https://xgboost.readthedocs.io/.
13. NIST SP 800-63B, *Digital Identity Guidelines: Authentication and Lifecycle Management*, 2017.
14. OWASP Foundation, *Password Storage Cheat Sheet*, https://cheatsheetseries.owasp.org/.
15. W3C, *Web Content Accessibility Guidelines (WCAG) 2.1*, 2018, https://www.w3.org/TR/WCAG21/.
16. Google, *Lighthouse Overview*, https://developer.chrome.com/docs/lighthouse/overview/ (web advice only; not applied as a native desktop score).

