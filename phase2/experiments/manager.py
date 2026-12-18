"""
Adaptive Experiment Manager.

Selects, schedules, and adapts the next useful receiver/DSP hypothesis
within a bounded compute/latency budget using SignalProfile evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Set, Tuple
import heapq

from phase2.investigation.engine import SignalProfile

DENSE_LINEAR_MODS: Set[str] = {"8PSK", "16PSK", "16QAM", "32QAM", "64QAM", "256QAM"}


@dataclass
class ExperimentSpec:
    """A single scheduled DSP/receiver experiment."""

    experiment_id: str
    hypothesis_id: str
    modulation: str
    symbol_rate_hz: float
    sps: float
    strategy: str  # "standard" | "rl_sync_fallback" | "harmonic_half" | "harmonic_double"
    priority_score: float
    estimated_cost_ms: float = 800.0
    source_reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExperimentOutcome:
    """Result recorded after executing an ExperimentSpec."""

    experiment_id: str
    hypothesis_id: str
    modulation: str
    symbol_rate_hz: float
    strategy: str
    sync_locked: bool = False
    sync_score: float = 0.0
    evm_percent: float = 100.0
    crc_passed: bool = False
    validation_confidence: float = 0.0
    overall_score: float = 0.0
    latency_ms: float = 0.0
    rejection_reason: str = ""
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class AdaptiveExperimentManager:
    """
    Budgeted, evidence-driven experiment scheduler for Stage 5 -> Path B.
    """

    def __init__(
        self,
        time_budget_ms: float = 15000.0,
        max_experiments: int = 8,
        min_sps: float = 1.4,
    ) -> None:
        self.time_budget_ms = float(time_budget_ms)
        self.max_experiments = int(max_experiments)
        self.min_sps = float(min_sps)

        self._pq: List[Tuple[float, int, ExperimentSpec]] = []
        self._seq: int = 0
        self._seen_keys: Set[Tuple[str, int, str]] = set()
        self._outcomes: List[ExperimentOutcome] = []
        self._pruned: List[Dict[str, Any]] = []
        self._elapsed_ms: float = 0.0
        self._early_stopped: bool = False
        self._sample_rate_hz: float = 0.0
        self._baud_confidence: float = 0.0

    @staticmethod
    def _norm_mod(mod: str) -> str:
        return str(mod).upper().strip()

    def _enqueue(self, spec: ExperimentSpec) -> bool:
        mod_norm = self._norm_mod(spec.modulation)
        if mod_norm in {"UNKNOWN", ""}:
            self._pruned.append({"modulation": mod_norm, "baud": spec.symbol_rate_hz, "reason": "UNKNOWN/OOD hypothesis"})
            return False
        if spec.symbol_rate_hz <= 0 or spec.sps < self.min_sps:
            self._pruned.append({
                "modulation": mod_norm,
                "baud": spec.symbol_rate_hz,
                "reason": f"Pruned: SPS={spec.sps:.2f} < {self.min_sps:.2f}",
            })
            return False

        key = (mod_norm, int(round(spec.symbol_rate_hz, -1)), spec.strategy)
        if key in self._seen_keys:
            return False
        self._seen_keys.add(key)

        self._seq += 1
        # Max-heap via negated priority_score
        heapq.heappush(self._pq, (-float(spec.priority_score), self._seq, spec))
        return True

    def initialize_from_profile(self, profile: SignalProfile, max_mods: int = 3, max_bauds: int = 3) -> None:
        """Populates initial experiment queue from Path A SignalProfile."""
        self._sample_rate_hz = float(profile.sample_rate_hz)
        mods = profile.modulation_top_k[:max_mods] if profile.modulation_top_k else []
        bauds = profile.symbol_rate_top_k[:max_bauds] if profile.symbol_rate_top_k else []
        if bauds:
            self._baud_confidence = float(bauds[0].get("probability", bauds[0].get("confidence", 0.0)))

        if profile.is_ood_unknown:
            self._pruned.append({
                "modulation": "UNKNOWN",
                "baud": 0.0,
                "reason": f"OOD/noise gate triggered (ood_score={profile.ood_score:.3f})",
            })
            return

        exp_idx = 0
        for m_item in mods:
            mod = str(m_item.get("class", "UNKNOWN"))
            m_prob = float(m_item.get("probability", 0.0))
            for b_item in bauds:
                baud = float(b_item.get("symbol_rate_hz", b_item.get("baud", 0.0)))
                b_prob = float(b_item.get("probability", b_item.get("confidence", 0.5)))
                sps = (self._sample_rate_hz / baud) if baud > 0 else 0.0
                prior = m_prob * max(0.05, b_prob)
                exp_idx += 1
                self._enqueue(
                    ExperimentSpec(
                        experiment_id=f"exp_{exp_idx:03d}",
                        hypothesis_id=f"hyp_{self._norm_mod(mod)}_{int(round(baud))}",
                        modulation=mod,
                        symbol_rate_hz=baud,
                        sps=round(sps, 3),
                        strategy="standard",
                        priority_score=round(prior, 5),
                        estimated_cost_ms=600.0 if not profile.degraded_channel else 1100.0,
                        source_reason="Initial Mod x Baud beam",
                    )
                )

    def should_stop(self) -> bool:
        if self._early_stopped:
            return True
        if len(self._outcomes) >= self.max_experiments:
            return True
        if self._elapsed_ms >= self.time_budget_ms:
            return True
        return len(self._pq) == 0

    def next_experiment(self) -> Optional[ExperimentSpec]:
        """Pops the highest-priority feasible experiment within remaining budget."""
        if self.should_stop():
            return None
        while self._pq:
            _, _, spec = heapq.heappop(self._pq)
            if (self._elapsed_ms + spec.estimated_cost_ms) <= self.time_budget_ms or len(self._outcomes) == 0:
                return spec
            self._pruned.append({
                "modulation": spec.modulation,
                "baud": spec.symbol_rate_hz,
                "strategy": spec.strategy,
                "reason": f"Skipped: exceeds remaining time budget ({self.time_budget_ms - self._elapsed_ms:.0f} ms left)",
            })
        return None

    def record_outcome(self, outcome: ExperimentOutcome) -> None:
        """
        Records experiment result, assigns rejection reasons on failure, and
        dynamically schedules follow-up recovery hypotheses when warranted.
        """
        self._elapsed_ms += max(0.0, float(outcome.latency_ms))
        if not outcome.crc_passed and not outcome.rejection_reason:
            if not outcome.sync_locked:
                outcome.rejection_reason = "Synchronization failed to lock"
            elif outcome.evm_percent > 35.0:
                outcome.rejection_reason = f"High post-sync EVM ({outcome.evm_percent:.1f}%)"
            else:
                outcome.rejection_reason = "CRC/frame validation failed"
        self._outcomes.append(outcome)

        # Early stop when CRC-verified and strong sync lock
        if outcome.crc_passed and outcome.sync_score >= 0.70:
            self._early_stopped = True
            return

        mod_clean = self._norm_mod(outcome.modulation).replace("-", "")
        # Adaptive RL fallback for dense PSK/QAM with poor EVM or sync failure
        if outcome.strategy == "standard" and mod_clean in DENSE_LINEAR_MODS:
            if (not outcome.sync_locked) or outcome.evm_percent > 35.0:
                self._seq += 1
                self._enqueue(
                    ExperimentSpec(
                        experiment_id=f"exp_rl_{self._seq:03d}",
                        hypothesis_id=outcome.hypothesis_id,
                        modulation=outcome.modulation,
                        symbol_rate_hz=outcome.symbol_rate_hz,
                        sps=(self._sample_rate_hz / outcome.symbol_rate_hz) if outcome.symbol_rate_hz > 0 else 0.0,
                        strategy="rl_sync_fallback",
                        priority_score=max(0.01, outcome.overall_score * 0.95 + 0.15),
                        estimated_cost_ms=1200.0,
                        source_reason="Adaptive RL fallback triggered by high EVM / sync miss",
                    )
                )

        # Adaptive baud harmonic probe when initial baud confidence is weak
        if outcome.strategy == "standard" and self._baud_confidence < 0.50 and outcome.symbol_rate_hz > 0:
            for mult, strat in [(0.5, "harmonic_half"), (2.0, "harmonic_double")]:
                h_baud = outcome.symbol_rate_hz * mult
                h_sps = (self._sample_rate_hz / h_baud) if h_baud > 0 else 0.0
                if h_sps >= self.min_sps:
                    self._seq += 1
                    self._enqueue(
                        ExperimentSpec(
                            experiment_id=f"exp_{strat}_{self._seq:03d}",
                            hypothesis_id=f"hyp_{self._norm_mod(outcome.modulation)}_{int(round(h_baud))}",
                            modulation=outcome.modulation,
                            symbol_rate_hz=h_baud,
                            sps=round(h_sps, 3),
                            strategy=strat,
                            priority_score=max(0.01, outcome.overall_score * 0.85 + 0.05),
                            estimated_cost_ms=800.0,
                            source_reason=f"Adaptive {strat} probe due to low baud confidence ({self._baud_confidence:.2f})",
                        )
                    )

    def best_outcome(self) -> Optional[ExperimentOutcome]:
        if not self._outcomes:
            return None
        return max(
            self._outcomes,
            key=lambda o: (bool(o.crc_passed), float(o.validation_confidence), float(o.overall_score), -float(o.evm_percent)),
        )

    @property
    def outcomes(self) -> List[ExperimentOutcome]:
        return list(self._outcomes)

    @property
    def pruned(self) -> List[Dict[str, Any]]:
        return list(self._pruned)

    @property
    def early_stopped(self) -> bool:
        return self._early_stopped
