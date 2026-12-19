"""
fsk.py
FSK Family Demodulator for 2-FSK and 4-FSK waveforms.
"""

from typing import Dict, Any, Optional, List
import numpy as np

from .models import DemodulationResult, DemodulationVariant, DemodulationQuality, DemodStatus
from .noise import estimate_noise_variance


def _kmeans_1d(values: np.ndarray, k: int, iters: int = 30) -> np.ndarray:
    """Deterministic 1-D k-means used to learn FSK tone levels blindly."""
    x = np.asarray(values, dtype=np.float64).ravel()
    if x.size == 0:
        return np.zeros(k, dtype=np.float64)
    centers = np.quantile(x, np.linspace(0.5 / k, 1.0 - 0.5 / k, k))
    for _ in range(iters):
        idx = np.argmin(np.abs(x[:, None] - centers[None, :]), axis=1)
        new = np.array([
            float(np.mean(x[idx == j])) if np.any(idx == j) else float(centers[j])
            for j in range(k)
        ], dtype=np.float64)
        if np.allclose(new, centers, atol=1e-7):
            break
        centers = new
    return np.sort(centers)


def demodulate_fsk(
    symbols: np.ndarray,
    candidate_id: str,
    modulation: str = "2-FSK",
    sample_rate_hz: float = 192000.0,
    symbol_rate_hz: float = 9600.0,
    sync_noise_var: Optional[float] = None,
    config: Optional[Dict[str, Any]] = None,
    symbol_frequencies_hz: Optional[np.ndarray] = None
) -> DemodulationResult:
    """
    Demodulate 2-FSK and 4-FSK waveforms into hard bits, soft LLRs, and tone-swap variants.
    """
    cfg = config or {}
    is_4fsk = "4" in modulation
    bps = 2 if is_4fsk else 1
    n_symbols = len(symbols)

    if n_symbols < 2:
        return DemodulationResult(
            candidate_id=candidate_id,
            modulation=modulation,
            modulation_family="FSK",
            success=False,
            status=DemodStatus.DEMOD_FAILED.value,
            failure_reason="Insufficient FSK symbols"
        )

    # 1. Extract instantaneous phase angle / frequency deviations.
    # When the FSK synchronizer supplies per-symbol instantaneous-frequency
    # estimates, use those directly. Adjacent-symbol phase differences alias
    # for 4-FSK (a full tone separation can exceed pi per symbol).
    use_tone_freqs = (
        symbol_frequencies_hz is not None
        and np.asarray(symbol_frequencies_hz).size == n_symbols
    )
    tone_centers = None
    if use_tone_freqs:
        freqs = np.asarray(symbol_frequencies_hz, dtype=np.float64).ravel()
        phase_diffs = freqs
    else:
        phase_diffs = np.angle(symbols[1:] * np.conj(symbols[:-1]))
        phase_diffs = np.concatenate([[phase_diffs[0]], phase_diffs])

    # Normalize tone deviations
    std_dev = np.std(phase_diffs) + 1e-6
    norm_dev = (phase_diffs - np.mean(phase_diffs)) / std_dev

    noise_var = sync_noise_var if (sync_noise_var and sync_noise_var > 1e-6) else 0.05

    if not is_4fsk:
        if use_tone_freqs:
            # Learn the two tone levels blindly; higher frequency is bit 0,
            # lower frequency is bit 1 (matches transmitter convention).
            tone_centers = _kmeans_1d(freqs, 2)
            tone_idx = np.argmin(np.abs(freqs[:, None] - tone_centers[None, :]), axis=1)
            hard_symbols = (1 - tone_idx).astype(np.int32)
            hard_bits = hard_symbols.astype(np.uint8)
        else:
            # 2-FSK: positive -> bit 0, negative -> bit 1
            hard_symbols = np.where(norm_dev >= 0, 0, 1).astype(np.int32)
            hard_bits = hard_symbols.astype(np.uint8)

        # LLR = 2 * norm_dev / noise_var (positive -> 0, negative -> 1)
        llrs = np.clip((2.0 * norm_dev / noise_var), -30.0, 30.0).astype(np.float32)
    else:
        if use_tone_freqs:
            tone_centers = _kmeans_1d(freqs, 4)
            tone_indices = np.argmin(np.abs(freqs[:, None] - tone_centers[None, :]), axis=1).astype(np.int32)
        else:
            # Fallback for callers that only pass complex symbol samples.
            tone_indices = np.zeros(n_symbols, dtype=np.int32)
            tone_indices[norm_dev < -1.0] = 0
            tone_indices[(norm_dev >= -1.0) & (norm_dev < 0.0)] = 1
            tone_indices[(norm_dev >= 0.0) & (norm_dev < 1.0)] = 2
            tone_indices[norm_dev >= 1.0] = 3

        gray_4fsk_map = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.uint8)
        hard_bits = gray_4fsk_map[tone_indices].flatten()
        hard_symbols = tone_indices

        # Soft LLRs based on normalized deviation; hard bits use learned centers.
        llr_b0 = -norm_dev * 2.0 / noise_var
        llr_b1 = (np.abs(norm_dev) - 1.0) * 2.0 / noise_var

        llrs = np.empty(n_symbols * 2, dtype=np.float32)
        llrs[0::2] = np.clip(llr_b0, -30.0, 30.0)
        llrs[1::2] = np.clip(llr_b1, -30.0, 30.0)

    # Telemetry
    evm_rms = float(np.std(norm_dev - np.round(norm_dev)))
    quality = DemodulationQuality(
        evm_rms=evm_rms,
        evm_percent=float(evm_rms * 100.0),
        evm_db=float(20.0 * np.log10(max(1e-4, evm_rms))),
        snr_estimate_db=float(-10.0 * np.log10(noise_var)),
        mean_decision_distance=float(np.mean(np.abs(norm_dev))),
        mean_decision_margin=0.5,
        mean_abs_llr=float(np.mean(np.abs(llrs))),
        low_confidence_bit_fraction=float(np.mean(np.abs(llrs) < 1.0)),
        demodulation_quality_score=float(max(0.0, min(1.0, 1.0 / (1.0 + evm_rms))))
    )

    # Variants: Normal and Swapped Tone Polarity
    variants = []
    nominal_var = DemodulationVariant(
        variant_id=f"{candidate_id}_tone_norm",
        ambiguity_type="tone_polarity",
        rotation_deg=0.0,
        symbol_count=n_symbols,
        bit_count=len(hard_bits),
        hard_bits=hard_bits,
        soft_llrs=llrs,
        quality=quality
    )
    variants.append(nominal_var)

    if is_4fsk and use_tone_freqs:
        reverse_bits = gray_4fsk_map[3 - tone_indices].flatten().astype(np.uint8)
        variants.append(DemodulationVariant(
            variant_id=f"{candidate_id}_tone_reverse",
            ambiguity_type="tone_order_reverse",
            rotation_deg=180.0,
            symbol_count=n_symbols,
            bit_count=len(reverse_bits),
            hard_bits=reverse_bits,
            soft_llrs=-llrs.astype(np.float32),
            quality=quality
        ))

    if cfg.get("ambiguity", {}).get("fsk", {}).get("allow_tone_label_swap", True):
        # Inverted tone polarity variant
        swapped_bits = (1 - hard_bits).astype(np.uint8)
        swapped_llrs = (-llrs).astype(np.float32)
        swap_var = DemodulationVariant(
            variant_id=f"{candidate_id}_tone_swap",
            ambiguity_type="tone_polarity",
            rotation_deg=180.0,
            symbol_count=n_symbols,
            bit_count=len(swapped_bits),
            hard_bits=swapped_bits,
            soft_llrs=swapped_llrs,
            quality=quality
        )
        variants.append(swap_var)

    result = DemodulationResult(
        candidate_id=candidate_id,
        modulation=modulation,
        modulation_family="FSK",
        success=True,
        status=DemodStatus.DEMOD_PASSED.value,
        symbol_count=n_symbols,
        bits_per_symbol=bps,
        bit_count=len(hard_bits),
        hard_symbol_indices=hard_symbols,
        hard_bits=hard_bits,
        soft_llrs=llrs,
        phase_variants=variants,
        quality=quality,
        noise_variance=noise_var,
        noise_source="instantaneous_frequency"
    )
    result.add_history_entry("fsk_demodulation", "DEMOD_PASSED", quality.to_dict())
    return result
