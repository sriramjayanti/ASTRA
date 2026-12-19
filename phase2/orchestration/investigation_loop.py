"""
Closed-loop coordinator combining:
1. SignalInvestigationEngine
2. AdaptiveExperimentManager
3. EvidenceGraphEngine
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Optional
import time
import numpy as np

from phase2.evidence.graph import EvidenceGraph, EvidenceGraphEngine
from phase2.experiments.manager import AdaptiveExperimentManager, ExperimentOutcome, ExperimentSpec
from phase2.investigation.engine import SignalInvestigationEngine, SignalProfile


@dataclass
class InvestigationReport:
    analysis_id: str
    profile: SignalProfile
    best_outcome: Optional[ExperimentOutcome]
    evidence_graph: EvidenceGraph
    total_latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "analysis_id": self.analysis_id,
            "profile": self.profile.to_dict(),
            "best_outcome": self.best_outcome.to_dict() if self.best_outcome else None,
            "evidence_summary": self.evidence_graph.summarize_decisions(),
            "total_latency_ms": round(self.total_latency_ms, 2),
        }


class ClosedLoopInvestigator:
    """
    Executes SignalInvestigation -> AdaptiveExperiment loop -> EvidenceGraph
    using a pluggable experiment executor callback (real receiver or test double).
    """

    def __init__(
        self,
        investigation_engine: Optional[SignalInvestigationEngine] = None,
        evidence_engine: Optional[EvidenceGraphEngine] = None,
        time_budget_ms: float = 15000.0,
        max_experiments: int = 8,
    ) -> None:
        self.investigation_engine = investigation_engine or SignalInvestigationEngine()
        self.evidence_engine = evidence_engine or EvidenceGraphEngine()
        self.time_budget_ms = float(time_budget_ms)
        self.max_experiments = int(max_experiments)

    def run(
        self,
        iq_data: np.ndarray,
        sample_rate_hz: float,
        analysis_id: str,
        hypothesis_provider: Callable[[np.ndarray, SignalProfile], Dict[str, Any]],
        experiment_executor: Callable[[np.ndarray, SignalProfile, ExperimentSpec], ExperimentOutcome],
        capture_id: str = "cap_0",
    ) -> InvestigationReport:
        t0 = time.perf_counter()
        graph = self.evidence_engine.create_graph(analysis_id=analysis_id)

        # 1. Investigate raw IQ across full capture
        profile = self.investigation_engine.investigate(
            iq_data=iq_data,
            sample_rate_hz=sample_rate_hz,
            capture_id=capture_id,
        )
        obs_spec_id = graph.add_observation(
            "Burst & Spectral Characterization",
            {
                "burst_start": profile.burst_start,
                "burst_end": profile.burst_end,
                "snr_db": profile.snr_db,
                "bandwidth_hz": profile.bandwidth_hz,
                "cfo_hz": profile.cfo_hz,
                "spectral_flatness": profile.spectral_flatness,
            },
        )

        burst_iq = iq_data[profile.burst_start : profile.burst_end]
        if len(burst_iq) == 0:
            burst_iq = iq_data

        # 2. Enrich profile with Path A hypotheses
        hyp_info = hypothesis_provider(burst_iq, profile)
        self.investigation_engine.update_with_hypotheses(
            profile,
            modulation_top_k=hyp_info.get("modulation_top_k", []),
            symbol_rate_top_k=hyp_info.get("symbol_rate_top_k", []),
            rf_family=hyp_info.get("rf_family", "UNKNOWN"),
            rf_confidence=float(hyp_info.get("rf_confidence", 0.0)),
            quality_flags=hyp_info.get("quality_flags", {}),
        )
        obs_ai_id = graph.add_observation(
            "Path A AI & Baud Observations",
            {
                "rf_family": profile.rf_family,
                "modulation_top_k": profile.modulation_top_k[:3],
                "symbol_rate_top_k": profile.symbol_rate_top_k[:3],
                "is_ood_unknown": profile.is_ood_unknown,
            },
        )

        # 3. Run Adaptive Experiment Manager loop
        mgr = AdaptiveExperimentManager(
            time_budget_ms=self.time_budget_ms,
            max_experiments=self.max_experiments,
        )
        mgr.initialize_from_profile(profile)

        for pruned_item in mgr.pruned:
            h_id = graph.add_hypothesis(
                f"{pruned_item.get('modulation', 'UNKNOWN')} @ {pruned_item.get('baud', 0)} Bd",
                pruned_item,
                supported_by=[obs_spec_id, obs_ai_id],
            )
            e_id = graph.add_experiment(h_id, "Pruned before execution", pruned_item)
            r_id = graph.add_result(e_id, "Not executed", {"skipped": True})
            v_id = graph.add_validation(r_id, "Pre-flight physical check", {"passed": False})
            graph.add_verdict(v_id, accepted=False, label="REJECTED", reason=pruned_item["reason"])

        hyp_nodes: Dict[str, str] = {}
        while not mgr.should_stop():
            spec = mgr.next_experiment()
            if spec is None:
                break

            if spec.hypothesis_id not in hyp_nodes:
                hyp_nodes[spec.hypothesis_id] = graph.add_hypothesis(
                    f"{spec.modulation} @ {spec.symbol_rate_hz:.1f} Bd",
                    {"modulation": spec.modulation, "symbol_rate_hz": spec.symbol_rate_hz, "sps": spec.sps},
                    supported_by=[obs_spec_id, obs_ai_id],
                )
            h_node = hyp_nodes[spec.hypothesis_id]
            e_node = graph.add_experiment(h_node, f"{spec.strategy}: {spec.experiment_id}", spec.to_dict())

            outcome = experiment_executor(burst_iq, profile, spec)
            mgr.record_outcome(outcome)

            r_node = graph.add_result(
                e_node,
                f"Sync={outcome.sync_locked}, EVM={outcome.evm_percent:.1f}%",
                {"sync_locked": outcome.sync_locked, "evm_percent": outcome.evm_percent, "score": outcome.overall_score},
            )
            v_node = graph.add_validation(
                r_node,
                "CRC & Frame Validation",
                {"crc_passed": outcome.crc_passed, "confidence": outcome.validation_confidence},
            )
            if outcome.crc_passed:
                graph.add_verdict(
                    v_node,
                    accepted=True,
                    label=f"ACCEPTED: {outcome.modulation} @ {outcome.symbol_rate_hz:.1f} Bd",
                    reason="CRC and synchronization checks passed",
                    data=outcome.to_dict(),
                )
            else:
                graph.add_verdict(
                    v_node,
                    accepted=False,
                    label=f"REJECTED: {outcome.modulation} @ {outcome.symbol_rate_hz:.1f} Bd ({outcome.strategy})",
                    reason=outcome.rejection_reason or "Validation failed",
                    data=outcome.to_dict(),
                )

        best = mgr.best_outcome()
        if best is not None:
            self.investigation_engine.update_with_recovery(
                profile,
                sync_metrics={"locked": best.sync_locked, "evm_percent": best.evm_percent, "sync_score": best.sync_score},
            )

        return InvestigationReport(
            analysis_id=analysis_id,
            profile=profile,
            best_outcome=best,
            evidence_graph=graph,
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
