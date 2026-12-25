"""Wideband multi-signal auto-channelizer (PSD peak detect -> DDC -> LPF -> decimate)."""

from __future__ import annotations

import wave
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
from scipy import signal as sp_signal

from .base import SignalContext


@dataclass
class DetectedChannel:
    """One isolated narrowband channel extracted from a wideband IQ capture."""

    channel_id: int
    offset_hz: float
    bandwidth_hz: float
    peak_snr_db: float
    context: SignalContext

    def to_dict(self) -> dict:
        return {
            "channel_id": self.channel_id,
            "offset_hz": round(self.offset_hz, 1),
            "bandwidth_hz": round(self.bandwidth_hz, 1),
            "peak_snr_db": round(self.peak_snr_db, 1),
            "sample_rate_hz": round(self.context.sample_rate_hz, 1),
            "num_samples": int(self.context.samples.size),
        }


def load_wav_iq(path: str | Path) -> Tuple[np.ndarray, float]:
    """Load mono audio or stereo IQ WAV cleanly across 8-bit unsigned, 16-bit, and 32-bit PCM."""
    with wave.open(str(path), "rb") as wf:
        sr = float(wf.getframerate())
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())

    if sw == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 127.5) / 127.5
    elif sw == 2:
        data = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 4:
        data = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {sw} bytes")

    if ch >= 2:
        n = (data.size // ch) * ch
        reshaped = data[:n].reshape(-1, ch)
        iq = (reshaped[:, 0] + 1j * reshaped[:, 1]).astype(np.complex64)
        return iq, sr
    return data.astype(np.float32), sr


def detect_channel_offsets(
    iq: np.ndarray,
    sample_rate_hz: float,
    min_snr_db: float = 10.0,
    min_separation_hz: float = 4000.0,
    max_channels: int = 8,
    nperseg: int = 4096,
) -> List[Tuple[float, float, float]]:
    """Detect distinct narrowband signal peaks in complex IQ via Welch PSD.

    Returns list of (offset_hz, est_bandwidth_hz, peak_snr_db) sorted by SNR descending.
    """
    z = np.asarray(iq, dtype=np.complex64)
    if z.size < 256 or sample_rate_hz <= 0.0:
        return []
    nfft = min(nperseg, max(256, 1 << int(np.floor(np.log2(z.size)))))
    freqs, psd = sp_signal.welch(z, fs=sample_rate_hz, nperseg=nfft, return_onesided=False)
    order = np.argsort(freqs)
    freqs = freqs[order]
    psd_db = 10.0 * np.log10(psd[order] + 1e-18)
    noise_floor = float(np.median(psd_db))
    df = float(freqs[1] - freqs[0]) if freqs.size > 1 else 1.0
    min_dist = max(1, int(round(min_separation_hz / max(df, 1e-6))))

    peaks, _props = sp_signal.find_peaks(
        psd_db,
        height=noise_floor + min_snr_db,
        distance=min_dist,
        prominence=max(4.0, 0.5 * min_snr_db),
    )
    found: List[Tuple[float, float, float]] = []
    for p in peaks:
        # Estimate occupied bandwidth around peak at (peak - 10 dB), clamped to [1 kHz, 25 kHz]
        thr = psd_db[p] - 10.0
        left = int(p)
        while left > 0 and psd_db[left - 1] >= thr:
            left -= 1
        right = int(p)
        while right < psd_db.size - 1 and psd_db[right + 1] >= thr:
            right += 1
        bw_hz = float(np.clip((right - left + 1) * df, 1000.0, min(25000.0, 0.4 * sample_rate_hz)))
        snr_db = float(psd_db[p] - noise_floor)
        found.append((float(freqs[p]), bw_hz, snr_db))

    found.sort(key=lambda item: item[2], reverse=True)
    return found[:max_channels]


def extract_channel(
    iq: np.ndarray,
    sample_rate_hz: float,
    offset_hz: float,
    target_bw_hz: float = 12500.0,
    target_sample_rate_hz: float = 24000.0,
) -> SignalContext:
    """Digitally down-convert, low-pass filter, and decimate one channel to baseband."""
    z = np.asarray(iq, dtype=np.complex64)
    t = np.arange(z.size, dtype=np.float64) / sample_rate_hz
    shifted = z.astype(np.complex128) * np.exp(-1j * 2.0 * np.pi * offset_hz * t)

    # Low-pass filter to isolate channel before decimation
    decim = max(1, int(sample_rate_hz // target_sample_rate_hz)) if sample_rate_hz > target_sample_rate_hz else 1
    out_fs = sample_rate_hz / decim
    cutoff = min(0.6 * target_bw_hz, 0.42 * out_fs)
    cutoff = max(100.0, min(cutoff, 0.45 * sample_rate_hz))
    sos = sp_signal.butter(5, cutoff / (0.5 * sample_rate_hz), btype="low", output="sos")
    filtered = sp_signal.sosfiltfilt(sos, shifted)
    decimated = filtered[::decim].astype(np.complex64)
    peak = float(np.max(np.abs(decimated))) if decimated.size else 0.0
    if peak > 1e-12:
        decimated = decimated / peak

    return SignalContext(
        samples=decimated,
        sample_rate_hz=float(out_fs),
        is_complex=True,
        center_freq_hz=offset_hz,
        metadata={"source_offset_hz": float(offset_hz), "target_bw_hz": float(target_bw_hz), "decimation": int(decim)},
    )


def channelize_wideband(
    iq: np.ndarray,
    sample_rate_hz: float,
    min_snr_db: float = 10.0,
    min_separation_hz: float = 4000.0,
    max_channels: int = 8,
    target_sample_rate_hz: float = 24000.0,
) -> List[DetectedChannel]:
    """Automatically detect and isolate up to max_channels narrowband signals from wideband IQ."""
    peaks = detect_channel_offsets(
        iq,
        sample_rate_hz,
        min_snr_db=min_snr_db,
        min_separation_hz=min_separation_hz,
        max_channels=max_channels,
    )
    channels: List[DetectedChannel] = []
    for idx, (off_hz, bw_hz, snr_db) in enumerate(peaks, start=1):
        ctx = extract_channel(
            iq,
            sample_rate_hz,
            offset_hz=off_hz,
            target_bw_hz=max(bw_hz, 12500.0),
            target_sample_rate_hz=target_sample_rate_hz,
        )
        channels.append(
            DetectedChannel(
                channel_id=idx,
                offset_hz=off_hz,
                bandwidth_hz=bw_hz,
                peak_snr_db=snr_db,
                context=ctx,
            )
        )
    return channels
