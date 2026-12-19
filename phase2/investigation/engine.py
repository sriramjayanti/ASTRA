"""
Signal Investigation Engine.

Characterizes captured IQ signals across the full capture duration (using
O(N) energy burst detection rather than blind prefix truncation) and maintains
a structured, evolving SignalProfile.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy import signal as sp_signal


@dataclass
class SignalProfile:
    """Structured signal characterization profile updated across Path A and Path B."""

    capture_id: str
    burst_id: str
    sample_rate_hz: float
    sample_count: int
    burst_start: int
    burst_end: int
    duration_ms: float
    power_dbfs: float
    noise_floor_dbfs: float
    snr_db: float
    bandwidth_hz: float
    cfo_hz: float
    spectral_flatness: float
    crest_factor: float
    rf_family: str = "UNKNOWN"
    rf_confidence: float = 0.0
    quality_flags: Dict[str, Any] = field(default_factory=dict)
    degraded_channel: bool = False
    modulation_top_k: List[Dict[str, Any]] = field(default_factory=list)
    symbol_rate_top_k: List[Dict[str, Any]] = field(default_factory=list)
    is_ood_unknown: bool = False
    ood_score: float = 0.0
    constellation_metrics: Dict[str, Any] = field(default_factory=dict)
    sync_metrics: Dict[str, Any] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class SignalInvestigationEngine:
    """
    Characterizes raw complex baseband IQ captures and maintains a SignalProfile.
    """

    def __init__(self, burst_threshold_db: float = 6.0, hangover_samples: int = 256) -> None:
        self.burst_threshold_db = float(burst_threshold_db)
        self.hangover_samples = int(hangover_samples)

    @staticmethod
    def detect_primary_burst(
        iq_data: np.ndarray,
        threshold_db: float = 6.0,
        hangover: int = 256,
        min_burst_len: int = 1024,
    ) -> Tuple[int, int, float]:
        """
        Vectorized O(N) burst detector across the full capture.
        Returns (start_idx, end_idx, estimated_noise_power).
        """
        n = len(iq_data)
        if n == 0:
            return 0, 0, 1e-12

        power = np.abs(iq_data.astype(np.complex64, copy=False)) ** 2
        # Smooth instantaneous power with a fast boxcar window
        win = min(64, max(8, n // 256))
        kernel = np.ones(win, dtype=np.float32) / float(win)
        smooth_p = np.convolve(power, kernel, mode="same")

        # 20th-percentile quantile resists high duty-cycle bursts better than median
        noise_pwr = float(np.quantile(smooth_p, 0.20))
        noise_pwr = max(noise_pwr, 1e-12)

        gamma = 10.0 ** (threshold_db / 10.0)
        active = smooth_p > (noise_pwr * gamma)
        if not np.any(active):
            return 0, n, noise_pwr

        idx = np.flatnonzero(active)
        # Find largest contiguous active region (with small gap tolerance)
        splits = np.where(np.diff(idx) > max(hangover, 512))[0] + 1
        groups = np.split(idx, splits)
        best_group = max(groups, key=len)

        start = max(0, int(best_group[0]) - hangover)
        end = min(n, int(best_group[-1]) + 1 + hangover)
        if (end - start) < min(min_burst_len, n):
            pad = (min(min_burst_len, n) - (end - start)) // 2
            start = max(0, start - pad)
            end = min(n, start + min(min_burst_len, n))
        return start, end, noise_pwr

    @staticmethod
    def estimate_spectral_metrics(
        iq_burst: np.ndarray,
        sample_rate_hz: float,
        out_of_burst_noise_pwr: Optional[float] = None,
    ) -> Dict[str, float]:
        """
        Computes Welch PSD, 95% occupied bandwidth, noise-floor SNR,
        spectral centroid CFO, spectral flatness, and crest factor.
        """
        n = len(iq_burst)
        if n < 16 or sample_rate_hz <= 0:
            return {
                "noise_floor_dbfs": -120.0,
                "snr_db": 0.0,
                "bandwidth_hz": 0.0,
                "cfo_hz": 0.0,
                "spectral_flatness": 1.0,
                "crest_factor": 1.0,
            }

        iq_c = iq_burst - np.mean(iq_burst)
        mag = np.abs(iq_c)
        rms = float(np.sqrt(np.mean(mag ** 2)) + 1e-12)
        crest = float(np.max(mag) / rms)

        nperseg = min(1024, max(64, 2 ** int(np.floor(np.log2(n)))))
        if nperseg > n:
            nperseg = n
        freqs, psd = sp_signal.welch(
            iq_c,
            fs=float(sample_rate_hz),
            nperseg=nperseg,
            return_onesided=False,
            scaling="density",
        )
        order = np.argsort(freqs)
        freqs = freqs[order]
        psd = np.maximum(psd[order].real, 1e-18)

        # Spectral flatness (geometric mean / arithmetic mean)
        geo_mean = float(np.exp(np.mean(np.log(psd))))
        arith_mean = float(np.mean(psd))
        flatness = float(np.clip(geo_mean / (arith_mean + 1e-18), 0.0, 1.0))

        # Noise floor from 20th-percentile PSD bins
        noise_psd = float(np.quantile(psd, 0.20))
        noise_floor_dbfs = 10.0 * np.log10(noise_psd * sample_rate_hz + 1e-12)

        # 95% Occupied Bandwidth (OBW)
        total_psd = float(np.sum(psd))
        cum_psd = np.cumsum(psd) / (total_psd + 1e-18)
        low_idx = int(np.searchsorted(cum_psd, 0.025))
        high_idx = int(np.searchsorted(cum_psd, 0.975))
        low_idx = max(0, min(low_idx, len(freqs) - 1))
        high_idx = max(low_idx, min(high_idx, len(freqs) - 1))
        obw_hz = float(max(0.0, freqs[high_idx] - freqs[low_idx]))

        # Excess power over noise floor inside OBW (or time-domain out-of-burst SNR for bursty captures)
        df = float(sample_rate_hz) / max(1, len(freqs))
        in_band = psd[low_idx : high_idx + 1]
        in_band_pwr = float(np.sum(in_band) * df)
        noise_in_band = float(noise_psd * len(in_band) * df)
        sig_pwr = max(0.0, in_band_pwr - noise_in_band)
        psd_snr_db = float(10.0 * np.log10((sig_pwr + 1e-12) / (noise_in_band + 1e-12)))

        if out_of_burst_noise_pwr is not None and out_of_burst_noise_pwr > 0:
            burst_pwr = float(np.mean(mag ** 2))
            time_sig_pwr = max(0.0, burst_pwr - out_of_burst_noise_pwr)
            time_snr_db = float(10.0 * np.log10((time_sig_pwr + 1e-12) / (out_of_burst_noise_pwr + 1e-12)))
            snr_db = max(psd_snr_db, time_snr_db)
            noise_floor_dbfs = min(noise_floor_dbfs, 10.0 * np.log10(out_of_burst_noise_pwr + 1e-12))
        else:
            snr_db = psd_snr_db
        snr_db = float(np.clip(snr_db, -20.0, 60.0))

        # Spectral centroid over excess PSD above noise floor
        excess = np.maximum(0.0, psd - 2.0 * noise_psd)
        excess_sum = float(np.sum(excess))
        if excess_sum > 1e-15:
            cfo_hz = float(np.sum(freqs * excess) / excess_sum)
        else:
            cfo_hz = 0.0

        return {
            "noise_floor_dbfs": round(noise_floor_dbfs, 2),
            "snr_db": round(snr_db, 2),
            "bandwidth_hz": round(obw_hz, 2),
            "cfo_hz": round(cfo_hz, 2),
            "spectral_flatness": round(flatness, 4),
            "crest_factor": round(crest, 4),
        }

    def investigate(
        self,
        iq_data: np.ndarray,
        sample_rate_hz: float,
        capture_id: str = "capture_0",
        burst_id: str = "burst_0",
    ) -> SignalProfile:
        """
        Builds an initial SignalProfile from raw IQ samples across the full capture.
        """
        iq_arr = np.asarray(iq_data, dtype=np.complex64)
        n = len(iq_arr)
        mean_pwr = float(np.mean(np.abs(iq_arr) ** 2)) if n > 0 else 0.0
        power_dbfs = round(10.0 * np.log10(mean_pwr + 1e-12), 2)

        b_start, b_end, time_noise_pwr = self.detect_primary_burst(
            iq_arr,
            threshold_db=self.burst_threshold_db,
            hangover=self.hangover_samples,
        )
        burst = iq_arr[b_start:b_end] if b_end > b_start else iq_arr
        is_partial_burst = (b_end - b_start) < int(0.90 * n)
        spec = self.estimate_spectral_metrics(
            burst,
            sample_rate_hz=float(sample_rate_hz),
            out_of_burst_noise_pwr=time_noise_pwr if is_partial_burst else None,
        )

        # Flat spectrum (flatness > 0.85) with low SNR (< 1.5 dB) suggests pure noise/OOD
        is_noise_like = spec["spectral_flatness"] > 0.85 and spec["snr_db"] < 1.5

        return SignalProfile(
            capture_id=capture_id,
            burst_id=burst_id,
            sample_rate_hz=float(sample_rate_hz),
            sample_count=n,
            burst_start=b_start,
            burst_end=b_end,
            duration_ms=round((n / float(sample_rate_hz)) * 1000.0, 2) if sample_rate_hz > 0 else 0.0,
            power_dbfs=power_dbfs,
            noise_floor_dbfs=spec["noise_floor_dbfs"],
            snr_db=spec["snr_db"],
            bandwidth_hz=spec["bandwidth_hz"],
            cfo_hz=spec["cfo_hz"],
            spectral_flatness=spec["spectral_flatness"],
            crest_factor=spec["crest_factor"],
            is_ood_unknown=is_noise_like,
            ood_score=round(spec["spectral_flatness"], 4) if is_noise_like else 0.0,
        )

    @staticmethod
    def update_with_hypotheses(
        profile: SignalProfile,
        modulation_top_k: List[Dict[str, Any]],
        symbol_rate_top_k: List[Dict[str, Any]],
        rf_family: str = "UNKNOWN",
        rf_confidence: float = 0.0,
        quality_flags: Optional[Dict[str, Any]] = None,
    ) -> SignalProfile:
        """Enriches the SignalProfile with Path A AI/DSP classification and baud hypotheses."""
        profile.modulation_top_k = list(modulation_top_k)
        profile.symbol_rate_top_k = list(symbol_rate_top_k)
        profile.rf_family = str(rf_family)
        profile.rf_confidence = float(rf_confidence)
        profile.quality_flags = dict(quality_flags or {})
        profile.degraded_channel = any(
            isinstance(v, dict) and float(v.get("probability", 0.0)) >= 0.60
            for k, v in profile.quality_flags.items()
            if k in {"low_snr", "multipath", "cfo_severe", "clipping"}
        )

        # Entropy / top-confidence OOD check
        top_mod = profile.modulation_top_k[0] if profile.modulation_top_k else {}
        top_prob = float(top_mod.get("probability", 0.0))
        top_cls = str(top_mod.get("class", "UNKNOWN")).upper()
        if top_cls == "UNKNOWN" or (profile.spectral_flatness > 0.85 and top_prob < 0.45):
            profile.is_ood_unknown = True
            profile.ood_score = round(max(profile.ood_score, 1.0 - top_prob), 4)
        return profile

    @staticmethod
    def update_with_recovery(
        profile: SignalProfile,
        sync_metrics: Optional[Dict[str, Any]] = None,
        constellation_metrics: Optional[Dict[str, Any]] = None,
    ) -> SignalProfile:
        """Enriches the SignalProfile with Path B post-synchronization measurements."""
        if sync_metrics:
            profile.sync_metrics = dict(sync_metrics)
        if constellation_metrics:
            profile.constellation_metrics = dict(constellation_metrics)
        return profile
