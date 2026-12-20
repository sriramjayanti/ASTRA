"""R2 Top-K evidence-beam fallback for GUI / batch recovery.

The legacy fast path (``run_full_pipeline``) is fast but uses a narrow
candidate search.  The R2 benchmark already has a proven blind recovery path:

    fusion top-K modulations x SymbolRateEstimator/transition/harmonic bauds
    -> Synchronization -> Demodulation -> CRC-16 scan
    -> early stop on a CRC-verified candidate

This module exposes that path as a legacy-shaped result so the R1 burst triage
and the R3 Batch-50 runner can use it *only when the fast path fails*.  No
ground truth is passed to inference; the payload comes from the CRC-verified
demodulated bits.
"""
from __future__ import annotations

import threading
from typing import Any, Dict, Optional

import numpy as np

_ENGINES: Optional[Dict[str, Any]] = None
_LOCK = threading.Lock()


def _get_engines() -> Dict[str, Any]:
    global _ENGINES
    if _ENGINES is not None:
        return _ENGINES
    # Lazy imports: the GUI starts faster and does not load the R2 models until
    # a legacy fast-path failure actually needs deep recovery.
    from astra_fusion.src.inference import ASTRAFusionEngine
    from astra_symbol_rate.src.inference import SymbolRateEstimator
    from astra_synchronization.src.inference import SynchronizationEngine
    from astra_demodulation.src.inference import DemodulationEngine
    from phase2.modulation_registry.registry import ModulationCapabilityRegistry
    from phase2.mentor_demo.r2_benchmark import select_benchmark_modulations

    _ENGINES = {
        "fusion": ASTRAFusionEngine(top_k=5, device="auto"),
        "sr": SymbolRateEstimator(top_k=10),
        "sync": SynchronizationEngine(),
        "demod": DemodulationEngine(),
        "registry": ModulationCapabilityRegistry(),
        "allowed": select_benchmark_modulations()["selected_modulations"],
    }
    return _ENGINES


def _crc_status(crc_pass: bool, sync_found: bool, evaluated: bool) -> str:
    if crc_pass:
        return "CRC_PASS"
    if not evaluated:
        return "CRC_UNAVAILABLE"
    return "CRC_FAIL" if sync_found else "FRAME_NOT_FOUND"


def recover_with_r2(iq: np.ndarray, sample_rate_hz: float, source_name: str,
                    capture_id: str = "capture", timeout_s: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """Run the R2 Top-K beam and return a legacy ``run_full_pipeline``-shaped dict.

    Returns ``None`` if the fallback cannot run, so callers can keep the legacy
    result.  This function is intentionally free of GUI imports so it is safe
    to call from QThread workers and from the batch backend.
    """
    try:
        with _LOCK:
            engines = _get_engines()
            from phase2.mentor_demo.r2_benchmark import R2Config, blind_analyze_capture
            from phase2.investigation.engine import SignalInvestigationEngine

            analysis = blind_analyze_capture(
                np.asarray(iq, dtype=np.complex64),
                float(sample_rate_hz),
                engines["fusion"], engines["sr"], engines["sync"], engines["demod"],
                engines["registry"],
                capture_id=str(capture_id), config=R2Config(),
                full_evidence=False, allowed_modulations=engines["allowed"],
            )
    except Exception:
        return None

    topk = analysis.get("topk") or {}
    top1 = analysis.get("top1") or {}
    candidates = list(analysis.get("candidates") or [])
    winner = next((c for c in candidates if c.get("is_winner") or c.get("selected")), None)
    ref = winner or top1

    mod = str(topk.get("winner_modulation") or ref.get("modulation") or "UNKNOWN")
    baud = float(topk.get("winner_symbol_rate_hz") or ref.get("symbol_rate_hz") or 0.0)
    crc_pass = bool(topk.get("crc_pass") or ref.get("crc_passed"))
    sync_found = bool(topk.get("sync_found") or ref.get("sync_found"))
    evaluated = bool(topk.get("evaluated", True))
    crc_status = _crc_status(crc_pass, sync_found, evaluated)
    payload_hex = str(topk.get("payload_hex") or ref.get("payload_hex") or "")
    payload_text = ""
    if payload_hex:
        try:
            payload_text = bytes.fromhex(payload_hex).decode("utf-8", errors="replace")
        except Exception:
            payload_text = str(ref.get("payload_ascii", "") or "")
    conf = 0.0
    fusion_top: list = []
    try:
        fusion = (analysis.get("classification") or {}).get("fusion") or {}
        conf = float(fusion.get("confidence", 0.0) or 0.0)
        fusion_top = list(fusion.get("top_k") or [])
    except Exception:
        pass
    evm = float(ref.get("evm_percent", 0.0) or 0.0)
    cfo = 0.0
    try:
        if baud > 0:
            from astra_synchronization.src.inference import SynchronizationEngine

            sres = engines["sync"].synchronize(
                np.asarray(iq, dtype=np.complex64),
                {"modulation": mod, "symbol_rate_hz": baud, "sample_rate_hz": float(sample_rate_hz)},
            )
            cfo = float(getattr(sres, "estimated_cfo_hz", 0.0) or 0.0)
            evm = float((getattr(sres, "lock_metrics", {}) or {}).get("evm_percent", evm) or evm)
    except Exception:
        pass
    snr = 0.0
    try:
        snr = float(SignalInvestigationEngine().estimate_spectral_metrics(
            np.asarray(iq, dtype=np.complex64), float(sample_rate_hz)).get("snr_db", 0.0) or 0.0)
    except Exception:
        pass

    offset = int(ref.get("sync_offset_bits", 0) or 0)
    payload_bits = len(payload_hex) * 4
    regions = []
    if sync_found or crc_pass:
        regions = [
            {"type": "SYNC", "start": offset, "end": offset + 32, "confidence": 0.99,
             "detail": "Recovered sync word 0x1ACFFC1D (Hamming score within tolerance)"},
            {"type": "HEADER", "start": offset + 32, "end": offset + 40, "confidence": 0.95,
             "detail": "LEN field (payload length)"},
            {"type": "PAYLOAD", "start": offset + 40, "end": offset + 40 + payload_bits, "confidence": 1.0 if crc_pass else 0.5,
             "detail": f"Recovered {len(payload_hex) // 2} bytes from demodulated bits"},
            {"type": "CRC-16", "start": offset + 40 + payload_bits, "end": offset + 56 + payload_bits,
             "confidence": 1.0 if crc_pass else 0.0,
             "detail": f"CRC-16-CCITT {ref.get('crc_received', '')} / {ref.get('crc_computed', '')}"},
        ]
    # Legacy-shaped stages so R1's BurstTriageWorker and R3's report builder can
    # consume the fallback without special-case parsing.
    mod_candidates = []
    for i, c in enumerate(fusion_top, start=1):
        mod_candidates.append({
            "rank": int(c.get("rank", i)), "class": c.get("class", "UNKNOWN"),
            "probability": float(c.get("probability", 0.0) or 0.0),
            "reason": "Fusion candidate; CRC-selected winner" if c.get("class") == mod else "Lower fusion probability / no CRC-valid frame selected",
        })
    ui_candidates = []
    for c in candidates[:12]:
        ui_candidates.append({
            "class": c.get("modulation", "UNKNOWN"), "modulation": c.get("modulation", "UNKNOWN"),
            "probability": float(c.get("sync_score", 0.0) or 0.0),
            "symbol_rate": float(c.get("symbol_rate_hz", 0.0) or 0.0),
            "reason": str(c.get("reason", "No CRC-valid frame")),
            "selected": bool(c.get("selected") or c.get("is_winner")),
        })
    pipeline_result = {
        "source_name": source_name,
        "final": {
            "modulation": mod, "symbol_rate_hz": baud, "overall_confidence": conf,
            "status": "VERIFIED" if crc_pass else "PARTIAL",
            "crc_valid": crc_pass, "crc_status": crc_status,
            "recovery_method": "r2_topk_fallback",
        },
        "stages": {
            "ingestion": {"snr_est_db": snr},
            "modulation": {"predicted": mod, "predicted_class": mod, "confidence": conf,
                           "top_k": mod_candidates, "top_candidates": mod_candidates},
            "symbol_rate": {"estimated_hz": baud, "estimated_baud": baud},
            "synchronization": {"cfo_hz": cfo, "evm_percent": evm},
            "validation": {"passed": crc_pass, "crc_valid": crc_pass, "crc_status": crc_status},
            "bitstream_transformer": {"regions": regions},
            "payload": {"ascii_preview": payload_text, "hex_preview": payload_hex,
                        "byte_count": len(payload_hex) // 2},
            "recovery": {
                "method": "r2_topk_fallback",
                "candidates_evaluated": int(topk.get("candidates_evaluated", len(candidates)) or 0),
                "reason": str(topk.get("reason", "") or ""),
            },
        },
    }
    return {
        "source_name": source_name,
        "final": pipeline_result["final"],
        "stages": pipeline_result["stages"],
        "pipeline_result": pipeline_result,
        "recovery_method": "r2_topk_fallback",
        "candidates": ui_candidates,
        "modulation": mod, "symbol_rate": baud, "confidence": conf,
        "cfo_hz": cfo, "snr_db": snr, "evm_percent": evm,
        "payload_text": payload_text, "payload_hex": payload_hex,
        "crc_passed": crc_pass, "crc_valid": crc_pass, "crc_status": crc_status,
        "frame_regions": regions,
    }
