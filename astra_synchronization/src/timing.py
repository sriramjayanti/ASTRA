"""
timing.py
Unified timing recovery router and coordinator.
"""

from typing import Tuple, Dict, Any, Optional
import numpy as np
from .gardner import gardner_recover
from .mueller_muller import mueller_muller_recover
from .models import TimingState
from .gardner import cubic_interpolate


def recover_timing(
    iq: np.ndarray,
    sps: float = 2.0,
    modulation: str = "QPSK",
    modulation_family: str = "PSK",
    timing_method: str = "gardner",
    use_refinement: bool = True,
    config: Optional[Dict[str, Any]] = None
) -> Tuple[np.ndarray, float, float, Dict[str, Any]]:
    """
    Perform symbol timing recovery and extract 1-sample-per-symbol on-time constellation points.
    
    Returns:
        (symbol_samples, timing_offset, timing_lock_score, metadata)
    """
    cfg = config or {}
    kp = float(cfg.get("gardner_loop_gain", 0.015))

    # Open-loop timing hypothesis mode (used with CRC validation by callers).
    fixed_phase = cfg.get("fixed_phase_samples")
    if fixed_phase is not None:
        phase = float(fixed_phase) % max(float(sps), 1e-9)
        positions = phase + np.arange(int((len(iq) - phase) // float(sps)), dtype=np.float64) * float(sps)
        positions = positions[(positions >= 0.0) & (positions < len(iq) - 2)]
        if len(positions) < 16:
            return np.asarray([], dtype=np.complex64), phase, 0.0, {
                "primary_method": "fixed_phase", "fixed_phase_samples": phase, "symbol_count": 0
            }
        symbols = np.asarray([cubic_interpolate(iq, float(p)) for p in positions], dtype=np.complex64)
        meta = {
            "primary_method": "fixed_phase",
            "fixed_phase_samples": float(phase),
            "timing_lock_score": 0.85,
            "timing_offset_samples": float(phase),
            "symbol_count": int(len(symbols)),
        }
        return symbols, float(phase), 0.85, meta

    # 1. Primary Timing Recovery (Non-Data-Aided Gardner)
    symbols, timing_offset, lock_score, state = gardner_recover(
        iq=iq,
        sps=sps,
        loop_gain_kp=kp
    )

    refined = False
    # 2. Optional Decision-Directed M&M Refinement for PSK/QAM when Gardner has reasonable lock
    if use_refinement and lock_score > 0.4 and modulation_family in ["PSK", "QAM"] and len(symbols) > 16:
        mm_kp = float(cfg.get("mm_loop_gain", 0.01))
        symbols_refined, _, mm_lock, _ = mueller_muller_recover(
            symbols_in=symbols,
            modulation=modulation,
            loop_gain_kp=mm_kp
        )
        if mm_lock >= lock_score:
            symbols = symbols_refined
            lock_score = mm_lock
            refined = True

    meta = {
        "primary_method": timing_method,
        "refined_with_mm": refined,
        "timing_lock_score": float(lock_score),
        "timing_offset_samples": float(timing_offset),
        "symbol_count": len(symbols)
    }

    return symbols, timing_offset, lock_score, meta
