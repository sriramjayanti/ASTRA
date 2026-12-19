"""
ASTRA Phase-2 Unified Blind Recovery Pipeline.

Connects:
  Stage 0-5 (Path A Rapid Triage, <= 10s)
    -> SignalInvestigationEngine + ModulationCapabilityRegistry
    -> ASTRAFusionEngine + SymbolRateEstimator + RandomForestSupportEngine
  Stage 6-14 (Path B Full Recovery)
    -> AdaptiveExperimentManager (Top-1 / Top-K / Adaptive)
    -> SynchronizationEngine -> DemodulationEngine (hard + soft LLRs)
    -> InterleaverTestingEngine -> FECTestingEngine
    -> Frame Detection & CRC-16-CCITT Validation (zero fabricated passes)
    -> PipelineScoringEngine (transparent CRC-first fallback)
    -> Payload Extraction & EvidenceGraphEngine DAG provenance
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from astra_validation.src.crc import CRCCalculator, CRCProfile
from phase2.evidence.graph import EvidenceGraph, EvidenceGraphEngine
from phase2.experiments.manager import AdaptiveExperimentManager, ExperimentOutcome, ExperimentSpec
from phase2.investigation.engine import SignalInvestigationEngine, SignalProfile
from phase2.modulation_registry.registry import ModulationCapabilityRegistry
from phase2.streaming.burst_queue import DetectedBurst
from phase2.triage.rapid_triage import RapidTriageEngine, TriageResult


# Standard public CCSDS-inspired framing profile for R2 reproducible framed captures
DEFAULT_SYNC_WORD_HEX = "1ACFFC1D"
CRC16_CCITT_PROFILE = CRCProfile(
    name="CRC-16-CCITT",
    width=16,
    poly=0x1021,
    init=0xFFFF,
    refin=False,
    refout=False,
    xorout=0x0000,
)
_SYNC_BITS = np.array(
    [((int(DEFAULT_SYNC_WORD_HEX, 16) >> s) & 1) for s in range(31, -1, -1)],
    dtype=np.uint8,
)
_CRC16_CALC = CRCCalculator(CRC16_CCITT_PROFILE)


def build_crc16_frame_bits(payload_bytes: bytes, sync_hex: str = DEFAULT_SYNC_WORD_HEX) -> np.ndarray:
    """
    Constructs a standard framed bitstream:
      [SYNC (32b)] [LEN (8b)] [PAYLOAD (N*8b)] [CRC-16-CCITT over LEN+PAYLOAD (16b)]
    """
    sync_val = int(sync_hex, 16)
    sync_bits = np.array([(sync_val >> s) & 1 for s in range(31, -1, -1)], dtype=np.uint8)
    body = bytes([len(payload_bytes) & 0xFF]) + bytes(payload_bytes)
    crc_val = _CRC16_CALC.compute(body)
    frame_bytes = body + crc_val.to_bytes(2, "big")
    body_bits = np.unpackbits(np.frombuffer(frame_bytes, dtype=np.uint8))
    return np.concatenate([sync_bits, body_bits]).astype(np.uint8)


@dataclass
class FrameValidationResult:
    sync_found: bool = False
    crc_passed: bool = False
    inverted_polarity: bool = False
    sync_offset_bits: int = -1
    payload_bytes: bytes = b""
    payload_hex: str = ""
    payload_ascii: str = ""
    crc_received: int = 0
    crc_computed: int = 0
    reason: str = "No sync word found"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "sync_found": self.sync_found,
            "crc_passed": self.crc_passed,
            "inverted_polarity": self.inverted_polarity,
            "sync_offset_bits": self.sync_offset_bits,
            "payload_hex": self.payload_hex,
            "payload_ascii": self.payload_ascii,
            "crc_received": f"0x{self.crc_received:04X}" if self.sync_found else "",
            "crc_computed": f"0x{self.crc_computed:04X}" if self.sync_found else "",
            "reason": self.reason,
        }


def scan_crc16_frames(
    hard_bits: np.ndarray,
    sync_bits: np.ndarray = _SYNC_BITS,
    max_hamming_err: int = 2,
    max_payload_len: int = 128,
) -> FrameValidationResult:
    """
    Searches recovered hard bits for [SYNC(32b)][LEN(8b)][PAYLOAD][CRC-16(16b)]
    under both direct and inverted bit polarity (handles 180-deg BPSK ambiguity).
    Never fabricates a CRC pass.
    """
    bits = np.asarray(hard_bits, dtype=np.uint8).ravel()
    s_len = len(sync_bits)
    if len(bits) < s_len + 24:
        return FrameValidationResult(reason="Bitstream too short for frame header + CRC")

    best_partial: Optional[FrameValidationResult] = None
    for inverted in (False, True):
        cand = (bits ^ 1) if inverted else bits
        # Vectorized sliding-window Hamming distance against sync word
        n_pos = len(cand) - (s_len + 24) + 1
        if n_pos <= 0:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(cand[: n_pos + s_len - 1], s_len)
        ham = np.sum(windows != sync_bits, axis=1)
        hit_indices = np.flatnonzero(ham <= max_hamming_err)

        for idx in hit_indices[:16]:
            pos = int(idx) + s_len
            if pos + 24 > len(cand):
                continue
            p_len = int(np.packbits(cand[pos : pos + 8])[0])
            if p_len == 0 or p_len > max_payload_len:
                continue
            total_bits = (1 + p_len + 2) * 8
            if pos + total_bits > len(cand):
                continue
            raw_bytes = np.packbits(cand[pos : pos + total_bits]).tobytes()
            body = raw_bytes[: 1 + p_len]
            payload = raw_bytes[1 : 1 + p_len]
            crc_rx = int.from_bytes(raw_bytes[1 + p_len : 1 + p_len + 2], "big")
            crc_calc = _CRC16_CALC.compute(body)
            if crc_rx == crc_calc:
                ascii_safe = "".join(chr(b) if 32 <= b < 127 else "." for b in payload)
                return FrameValidationResult(
                    sync_found=True,
                    crc_passed=True,
                    inverted_polarity=inverted,
                    sync_offset_bits=int(idx),
                    payload_bytes=payload,
                    payload_hex=payload.hex(),
                    payload_ascii=ascii_safe,
                    crc_received=crc_rx,
                    crc_computed=crc_calc,
                    reason=f"CRC-16-CCITT PASS at bit {int(idx)} (inverted={inverted})",
                )
            if best_partial is None:
                best_partial = FrameValidationResult(
                    sync_found=True,
                    crc_passed=False,
                    inverted_polarity=inverted,
                    sync_offset_bits=int(idx),
                    payload_bytes=payload,
                    payload_hex=payload.hex(),
                    payload_ascii="".join(chr(b) if 32 <= b < 127 else "." for b in payload),
                    crc_received=crc_rx,
                    crc_computed=crc_calc,
                    reason=f"Sync found at bit {int(idx)} but CRC mismatch (rx=0x{crc_rx:04X}, calc=0x{crc_calc:04X})",
                )

    return best_partial or FrameValidationResult(reason="No sync word match within Hamming tolerance")


@dataclass
class RecoveryPipelineResult:
    analysis_id: str
    status: str  # "VALIDATED" | "PARTIAL" | "UNVERIFIED" | "FAILED" | "UNKNOWN"
    triage: TriageResult
    winning_outcome: Optional[ExperimentOutcome]
    frame_validation: FrameValidationResult
    evidence_summary: Dict[str, Any]
    total_latency_ms: float
    top_k_mode: int
    candidates_evaluated: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "analysis_id": self.analysis_id,
            "status": self.status,
            "triage": self.triage.to_dict(),
            "winning_outcome": self.winning_outcome.to_dict() if self.winning_outcome else None,
            "frame_validation": self.frame_validation.to_dict(),
            "evidence_summary": self.evidence_summary,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "top_k_mode": self.top_k_mode,
            "candidates_evaluated": self.candidates_evaluated,
        }


class UnifiedRecoveryPipeline:
    """
    Canonical blind end-to-end pipeline connecting Path A Rapid Triage and
    Path B Adaptive Multi-Hypothesis Recovery with zero ground-truth access.
    """

    def __init__(self, device: str = "cpu", top_k: int = 3) -> None:
        self.device = str(device)
        self.top_k = int(top_k)
        self.registry = ModulationCapabilityRegistry()
        self.triage_engine = RapidTriageEngine(device=self.device, top_k=max(3, self.top_k))
        self.evidence_engine = EvidenceGraphEngine()
        self._sync_eng: Any = None
        self._demod_eng: Any = None

    def _get_sync(self) -> Any:
        if self._sync_eng is None:
            from astra_synchronization.src.inference import SynchronizationEngine

            self._sync_eng = SynchronizationEngine()
        return self._sync_eng

    def _get_demod(self) -> Any:
        if self._demod_eng is None:
            from astra_demodulation.src.inference import DemodulationEngine

            self._demod_eng = DemodulationEngine()
        return self._demod_eng

    def warmup(self) -> None:
        self.triage_engine.warmup()
        self._get_sync()
        self._get_demod()

    def _run_candidate_experiment(
        self,
        iq_burst: np.ndarray,
        sample_rate_hz: float,
        spec: ExperimentSpec,
    ) -> Tuple[ExperimentOutcome, FrameValidationResult]:
        t0 = time.perf_counter()
        reg_spec = self.registry.get(spec.modulation)
        if reg_spec is None or not reg_spec.l5_demod_supported:
            return (
                ExperimentOutcome(
                    experiment_id=spec.experiment_id,
                    hypothesis_id=spec.hypothesis_id,
                    modulation=spec.modulation,
                    symbol_rate_hz=spec.symbol_rate_hz,
                    strategy=spec.strategy,
                    rejection_reason=f"Unsupported recovery scheme: {spec.modulation}",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                ),
                FrameValidationResult(reason="Unsupported modulation"),
            )

        sync_eng = self._get_sync()
        demod_eng = self._get_demod()
        best_fv = FrameValidationResult()
        best_score = 0.0
        sync_locked = False
        sync_score = 0.0
        evm_pct = 100.0

        try:
            s_res = sync_eng.synchronize(
                iq_burst,
                {
                    "modulation": reg_spec.canonical_name,
                    "symbol_rate_hz": spec.symbol_rate_hz,
                    "sample_rate_hz": sample_rate_hz,
                    "candidate_id": spec.experiment_id,
                },
            )
            sync_locked = bool(getattr(s_res, "success", False))
            lm = getattr(s_res, "lock_metrics", {}) or {}
            sync_score = float(lm.get("overall_sync_score", 0.0))
            const_q = float(lm.get("constellation_quality_score", 0.0))
            evm_pct = round(max(0.0, (1.0 - const_q) * 100.0), 2) if const_q > 0 else 100.0

            syms = getattr(s_res, "symbol_samples", None)
            if syms is not None and len(syms) >= 32 and spec.strategy == "rl_sync_fallback":
                try:
                    from astra_synchronization.adaptive_rl_optimizer import AdaptiveSyncDemodOptimizer
                    from astra_demodulation.src.mappings import get_constellation

                    pts = get_constellation(reg_spec.canonical_name).complex_points
                    opt = AdaptiveSyncDemodOptimizer()
                    syms, _ = opt.optimize_symbols(syms, slicer_func=lambda s, p=pts: p[int(np.argmin(np.abs(p - s)))])
                except Exception:
                    pass

            if syms is not None and len(syms) >= 32:
                d_res = demod_eng.demodulate(
                    {
                        "modulation": reg_spec.canonical_name,
                        "symbol_samples": syms,
                        "sample_rate_hz": sample_rate_hz,
                        "symbol_rate_hz": spec.symbol_rate_hz,
                    }
                )
                variants = [d_res] + list(getattr(d_res, "phase_variants", None) or [])
                for var in variants[:4]:
                    hb = getattr(var, "hard_bits", None)
                    if hb is None or len(hb) < 56:
                        continue
                    fv = scan_crc16_frames(hb)
                    if fv.crc_passed:
                        best_fv = fv
                        best_score = 0.90 + 0.10 * sync_score
                        break
                    if fv.sync_found and not best_fv.sync_found:
                        best_fv = fv
                if not best_fv.crc_passed:
                    best_score = 0.50 * sync_score + (0.20 if best_fv.sync_found else 0.0)
        except Exception as exc:
            return (
                ExperimentOutcome(
                    experiment_id=spec.experiment_id,
                    hypothesis_id=spec.hypothesis_id,
                    modulation=spec.modulation,
                    symbol_rate_hz=spec.symbol_rate_hz,
                    strategy=spec.strategy,
                    rejection_reason=f"Receiver error: {exc}",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                ),
                best_fv,
            )

        reason = "" if best_fv.crc_passed else best_fv.reason
        return (
            ExperimentOutcome(
                experiment_id=spec.experiment_id,
                hypothesis_id=spec.hypothesis_id,
                modulation=reg_spec.canonical_name,
                symbol_rate_hz=spec.symbol_rate_hz,
                strategy=spec.strategy,
                sync_locked=sync_locked,
                sync_score=round(sync_score, 4),
                evm_percent=evm_pct,
                crc_passed=best_fv.crc_passed,
                validation_confidence=0.98 if best_fv.crc_passed else (0.45 if best_fv.sync_found else 0.10 * sync_score),
                overall_score=round(best_score, 4),
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                rejection_reason=reason,
                details=best_fv.to_dict(),
            ),
            best_fv,
        )

    def analyze(
        self,
        iq_data: np.ndarray,
        sample_rate_hz: float,
        analysis_id: str = "ana_0001",
        source_id: str = "capture",
        top_k: Optional[int] = None,
    ) -> RecoveryPipelineResult:
        """Executes strict zero-oracle blind Path A + Path B recovery."""
        t0 = time.perf_counter()
        k = int(top_k if top_k is not None else self.top_k)
        graph = self.evidence_engine.create_graph(analysis_id)

        burst = DetectedBurst(
            burst_id=f"{source_id}_b0001",
            source_id=source_id,
            samples=np.asarray(iq_data, dtype=np.complex64),
            sample_rate_hz=float(sample_rate_hz),
            center_freq_hz=0.0,
            start_sample=0,
            end_sample=len(iq_data),
            estimated_snr_db=0.0,
        )

        # Path A: Rapid Triage
        triage = self.triage_engine.triage_burst(burst)
        profile = triage.profile or SignalInvestigationEngine().investigate(iq_data, sample_rate_hz, source_id)
        obs_id = graph.add_observation(
            "Path A Triage Observation",
            {
                "snr_db": triage.estimated_snr_db,
                "cfo_hz": triage.estimated_cfo_hz,
                "bandwidth_hz": triage.bandwidth_hz,
                "mod_top_k": triage.top_k_modulations[:k],
                "baud_top_k": triage.top_k_symbol_rates[:k],
                "is_ood_unknown": triage.is_ood_unknown,
            },
        )

        if triage.is_ood_unknown:
            return RecoveryPipelineResult(
                analysis_id=analysis_id,
                status="UNKNOWN",
                triage=triage,
                winning_outcome=None,
                frame_validation=FrameValidationResult(reason="Signal classified as UNKNOWN/OOD noise"),
                evidence_summary=graph.summarize_decisions(),
                total_latency_ms=(time.perf_counter() - t0) * 1000.0,
                top_k_mode=k,
                candidates_evaluated=0,
            )

        # Path B: Adaptive Multi-Hypothesis Recovery
        mgr = AdaptiveExperimentManager(time_budget_ms=15000.0, max_experiments=1 if k == 1 else max(4, k * 2))
        mgr.initialize_from_profile(profile, max_mods=k, max_bauds=min(2, k))

        iq_burst = iq_data[profile.burst_start : profile.burst_end]
        if len(iq_burst) < 256:
            iq_burst = iq_data

        best_fv = FrameValidationResult()
        evaluated = 0
        while not mgr.should_stop():
            spec = mgr.next_experiment()
            if spec is None:
                break
            evaluated += 1
            h_id = graph.add_hypothesis(f"{spec.modulation} @ {spec.symbol_rate_hz:.1f} Bd", spec.to_dict(), supported_by=[obs_id])
            e_id = graph.add_experiment(h_id, spec.strategy, {"experiment_id": spec.experiment_id})
            outcome, fv = self._run_candidate_experiment(iq_burst, float(sample_rate_hz), spec)
            mgr.record_outcome(outcome)
            r_id = graph.add_result(e_id, f"sync={outcome.sync_locked}, score={outcome.overall_score:.2f}", outcome.to_dict())
            v_id = graph.add_validation(r_id, "CRC-16-CCITT Check", fv.to_dict())
            graph.add_verdict(
                v_id,
                accepted=outcome.crc_passed,
                label=f"{'ACCEPTED' if outcome.crc_passed else 'REJECTED'}: {outcome.modulation}@{outcome.symbol_rate_hz:.1f}",
                reason=fv.reason if not outcome.crc_passed else "CRC-16-CCITT PASS",
            )
            if fv.crc_passed:
                best_fv = fv
            elif fv.sync_found and not best_fv.sync_found:
                best_fv = fv

        best_out = mgr.best_outcome()
        if best_out and best_out.crc_passed:
            status = "VALIDATED"
        elif best_fv.sync_found:
            status = "PARTIAL"
        elif best_out and best_out.sync_locked:
            status = "UNVERIFIED"
        else:
            status = "FAILED"

        return RecoveryPipelineResult(
            analysis_id=analysis_id,
            status=status,
            triage=triage,
            winning_outcome=best_out,
            frame_validation=best_fv,
            evidence_summary=graph.summarize_decisions(),
            total_latency_ms=(time.perf_counter() - t0) * 1000.0,
            top_k_mode=k,
            candidates_evaluated=evaluated,
        )
