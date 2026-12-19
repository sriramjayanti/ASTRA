"""Unit tests for Phase 2 Investigation, Adaptive Experiments, and Evidence Graph."""

from __future__ import annotations

import json
import numpy as np

from phase2.evidence import EvidenceGraphEngine
from phase2.experiments import AdaptiveExperimentManager, ExperimentOutcome
from phase2.investigation import SignalInvestigationEngine
from phase2.orchestration import ClosedLoopInvestigator


def _make_burst_qpsk(n_total: int = 100_000, burst_start: int = 45_000, burst_len: int = 10_000, fs: float = 1_000_000.0, cfo_hz: float = 5000.0) -> np.ndarray:
    rng = np.random.default_rng(42)
    iq = (rng.standard_normal(n_total) + 1j * rng.standard_normal(n_total)).astype(np.complex64) * 0.05
    t = np.arange(burst_len, dtype=np.float64) / fs
    syms = np.exp(1j * (np.pi / 4.0 + (np.pi / 2.0) * rng.integers(0, 4, size=burst_len)))
    burst = (syms * np.exp(1j * 2.0 * np.pi * cfo_hz * t)).astype(np.complex64)
    iq[burst_start : burst_start + burst_len] += burst * 2.0
    return iq


def test_signal_investigation_detects_late_burst_and_noise_ood() -> None:
    engine = SignalInvestigationEngine()
    iq = _make_burst_qpsk()
    profile = engine.investigate(iq, sample_rate_hz=1_000_000.0, capture_id="cap_1")

    # Must detect burst past the old 32,768 sample truncation boundary
    assert profile.sample_count == 100_000
    assert profile.burst_start >= 40_000
    assert profile.burst_end <= 60_000
    assert profile.snr_db > 10.0
    assert not profile.is_ood_unknown

    # Pure AWGN must be flagged as OOD/UNKNOWN
    rng = np.random.default_rng(7)
    noise = (rng.standard_normal(32768) + 1j * rng.standard_normal(32768)).astype(np.complex64) * 0.1
    noise_prof = engine.investigate(noise, sample_rate_hz=192_000.0, capture_id="noise_1")
    assert noise_prof.spectral_flatness > 0.80
    assert noise_prof.is_ood_unknown


def test_adaptive_experiment_manager_prunes_schedules_and_early_stops() -> None:
    eng = SignalInvestigationEngine()
    iq = _make_burst_qpsk(n_total=20_000, burst_start=2_000, burst_len=8_000)
    prof = eng.investigate(iq, sample_rate_hz=100_000.0)
    eng.update_with_hypotheses(
        prof,
        modulation_top_k=[{"class": "16QAM", "probability": 0.65}, {"class": "QPSK", "probability": 0.30}],
        symbol_rate_top_k=[
            {"symbol_rate_hz": 90_000.0, "probability": 0.40},  # SPS=1.11 < 1.4 -> must be pruned
            {"symbol_rate_hz": 20_000.0, "probability": 0.35},  # SPS=5.0 -> valid
        ],
    )

    mgr = AdaptiveExperimentManager(time_budget_ms=10_000.0, max_experiments=8)
    mgr.initialize_from_profile(prof)

    # 90 kBd must be pruned due to SPS < 1.4
    assert any("SPS=" in p["reason"] for p in mgr.pruned)

    first = mgr.next_experiment()
    assert first is not None
    assert first.modulation == "16QAM"
    assert first.strategy == "standard"

    # Simulate failed dense-QAM with high EVM -> should trigger rl_sync_fallback & harmonic probes
    mgr.record_outcome(
        ExperimentOutcome(
            experiment_id=first.experiment_id,
            hypothesis_id=first.hypothesis_id,
            modulation=first.modulation,
            symbol_rate_hz=first.symbol_rate_hz,
            strategy=first.strategy,
            sync_locked=True,
            sync_score=0.45,
            evm_percent=48.0,
            crc_passed=False,
            overall_score=0.30,
            latency_ms=400.0,
        )
    )
    assert not mgr.should_stop()

    # Collect subsequent scheduled strategies until CRC passes
    strategies_seen = []
    while not mgr.should_stop():
        nxt = mgr.next_experiment()
        assert nxt is not None
        strategies_seen.append(nxt.strategy)
        crc_ok = nxt.modulation == "QPSK"
        mgr.record_outcome(
            ExperimentOutcome(
                experiment_id=nxt.experiment_id,
                hypothesis_id=nxt.hypothesis_id,
                modulation=nxt.modulation,
                symbol_rate_hz=nxt.symbol_rate_hz,
                strategy=nxt.strategy,
                sync_locked=True,
                sync_score=0.88 if crc_ok else 0.40,
                evm_percent=12.0 if crc_ok else 42.0,
                crc_passed=crc_ok,
                validation_confidence=0.95 if crc_ok else 0.10,
                overall_score=0.95 if crc_ok else 0.25,
                latency_ms=300.0,
            )
        )

    assert "rl_sync_fallback" in strategies_seen
    assert mgr.early_stopped is True
    best = mgr.best_outcome()
    assert best is not None and best.crc_passed is True and best.modulation == "QPSK"


def test_evidence_graph_and_closed_loop_investigator() -> None:
    iq = _make_burst_qpsk(n_total=30_000, burst_start=5_000, burst_len=12_000)
    loop = ClosedLoopInvestigator(time_budget_ms=10_000.0, max_experiments=6)

    def fake_hyps(_burst: np.ndarray, _prof):
        return {
            "modulation_top_k": [{"class": "8PSK", "probability": 0.55}, {"class": "QPSK", "probability": 0.45}],
            "symbol_rate_top_k": [{"symbol_rate_hz": 50_000.0, "probability": 0.80}],
            "rf_family": "PSK",
            "rf_confidence": 0.90,
        }

    def fake_exec(_burst: np.ndarray, _prof, spec):
        ok = spec.modulation == "QPSK"
        return ExperimentOutcome(
            experiment_id=spec.experiment_id,
            hypothesis_id=spec.hypothesis_id,
            modulation=spec.modulation,
            symbol_rate_hz=spec.symbol_rate_hz,
            strategy=spec.strategy,
            sync_locked=True,
            sync_score=0.90 if ok else 0.55,
            evm_percent=11.0 if ok else 44.0,
            crc_passed=ok,
            validation_confidence=0.96 if ok else 0.12,
            overall_score=0.94 if ok else 0.30,
            latency_ms=250.0,
        )

    report = loop.run(
        iq_data=iq,
        sample_rate_hz=1_000_000.0,
        analysis_id="ana_test_001",
        hypothesis_provider=fake_hyps,
        experiment_executor=fake_exec,
        capture_id="cap_test_001",
    )

    assert report.best_outcome is not None and report.best_outcome.crc_passed is True
    summary = report.evidence_graph.summarize_decisions()
    assert summary["acyclic"] is True
    assert len(summary["accepted"]) == 1
    assert len(summary["rejected"]) >= 1
    parsed = json.loads(report.evidence_graph.to_json())
    assert parsed["analysis_id"] == "ana_test_001"
    assert len(parsed["nodes"]) >= 6
