"""
Automatic Streaming Burst Detector & Bounded Queue (R1).

Detects RF bursts continuously from incoming IQChunks without manual cropping
and enqueues DetectedBurst objects for Path A Rapid Triage (<= 10s).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import queue
from typing import Any, Dict, List, Optional
import numpy as np

from phase2.sources.base import IQChunk


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class DetectedBurst:
    burst_id: str
    source_id: str
    samples: np.ndarray
    sample_rate_hz: float
    center_freq_hz: float
    start_sample: int
    end_sample: int
    estimated_snr_db: float
    detected_utc: str = field(default_factory=_utc_now)
    metadata: Dict[str, Any] = field(default_factory=dict)


class StreamingBurstDetector:
    """
    Stateful streaming energy/squelch burst detector.
    Tracks a running noise floor and emits complete bursts automatically.
    """

    def __init__(
        self,
        threshold_db: float = 5.0,
        min_burst_samples: int = 2048,
        max_burst_samples: int = 65536,
        hangover_chunks: int = 1,
    ) -> None:
        self.threshold_db = float(threshold_db)
        self.min_burst_samples = int(min_burst_samples)
        self.max_burst_samples = int(max_burst_samples)
        self.hangover_chunks = int(hangover_chunks)

        self._noise_floor_pwr: Optional[float] = None
        self._in_burst: bool = False
        self._hangover_left: int = 0
        self._burst_buf: List[np.ndarray] = []
        self._burst_len: int = 0
        self._burst_start_sample: int = 0
        self._sample_cursor: int = 0
        self._burst_seq: int = 0
        self._last_chunk: Optional[IQChunk] = None
        self._fallback_buf: List[np.ndarray] = []
        self._fallback_len: int = 0

    def _emit_current(self) -> Optional[DetectedBurst]:
        if self._burst_len < self.min_burst_samples or self._last_chunk is None:
            self._burst_buf.clear()
            self._burst_len = 0
            self._in_burst = False
            return None

        merged = np.concatenate(self._burst_buf).astype(np.complex64, copy=False)
        sig_pwr = float(np.mean(np.abs(merged) ** 2))
        noise_pwr = max(float(self._noise_floor_pwr or 1e-12), 1e-12)
        snr_db = float(np.clip(10.0 * np.log10(max(1e-12, sig_pwr - noise_pwr) / noise_pwr), -10.0, 60.0))

        self._burst_seq += 1
        burst = DetectedBurst(
            burst_id=f"{self._last_chunk.source_id}_b{self._burst_seq:04d}",
            source_id=self._last_chunk.source_id,
            samples=merged,
            sample_rate_hz=self._last_chunk.sample_rate_hz,
            center_freq_hz=self._last_chunk.center_freq_hz,
            start_sample=self._burst_start_sample,
            end_sample=self._burst_start_sample + len(merged),
            estimated_snr_db=round(snr_db, 2),
            metadata=dict(self._last_chunk.metadata),
        )
        self._burst_buf.clear()
        self._burst_len = 0
        self._in_burst = False
        return burst

    def feed(self, chunk: IQChunk) -> List[DetectedBurst]:
        """Feeds one IQChunk and returns any completed DetectedBurst objects."""
        arr = np.asarray(chunk.samples, dtype=np.complex64).ravel()
        n = len(arr)
        if n == 0:
            return []

        self._last_chunk = chunk
        pwr = np.abs(arr) ** 2
        # Estimate noise floor from 20th percentile of sub-blocks in this chunk
        blk_size = min(256, max(16, n // 16))
        n_blks = max(1, n // blk_size)
        blk_pwr = np.mean(pwr[: n_blks * blk_size].reshape(n_blks, blk_size), axis=1)
        chunk_noise = float(np.quantile(blk_pwr, 0.20))

        if self._noise_floor_pwr is None:
            self._noise_floor_pwr = max(chunk_noise, 1e-12)
        else:
            # Slow update only when chunk noise is close to or below current floor
            if chunk_noise < self._noise_floor_pwr * 2.0:
                self._noise_floor_pwr = 0.85 * self._noise_floor_pwr + 0.15 * max(chunk_noise, 1e-12)

        gamma = 10.0 ** (self.threshold_db / 10.0)
        peak_blk_pwr = float(np.quantile(blk_pwr, 0.90))
        is_active = peak_blk_pwr > (self._noise_floor_pwr * gamma)

        emitted: List[DetectedBurst] = []
        if is_active:
            if not self._in_burst:
                self._in_burst = True
                self._burst_start_sample = self._sample_cursor
            self._hangover_left = self.hangover_chunks
            self._burst_buf.append(arr)
            self._burst_len += n
            if self._burst_len >= self.max_burst_samples:
                b = self._emit_current()
                if b is not None:
                    emitted.append(b)
        elif self._in_burst:
            if self._hangover_left > 0:
                self._hangover_left -= 1
                self._burst_buf.append(arr)
                self._burst_len += n
            else:
                b = self._emit_current()
                if b is not None:
                    emitted.append(b)
        elif self._burst_seq == 0 and self._fallback_len < self.max_burst_samples:
            self._fallback_buf.append(arr)
            self._fallback_len += n

        self._sample_cursor += n
        return emitted

    def flush(self, emit_continuous_if_none: bool = True) -> Optional[DetectedBurst]:
        """Flushes any in-progress burst (or continuous stream fallback) at end of stream."""
        if self._in_burst and self._burst_len > 0:
            return self._emit_current()
        if emit_continuous_if_none and self._burst_seq == 0 and self._fallback_len >= self.min_burst_samples and self._last_chunk is not None:
            self._burst_buf = list(self._fallback_buf)
            self._burst_len = self._fallback_len
            self._burst_start_sample = 0
            self._fallback_buf.clear()
            self._fallback_len = 0
            return self._emit_current()
        return None


class BoundedBurstQueue:
    """Thread-safe bounded queue with drop-oldest/drop-new backpressure tracking."""

    def __init__(self, maxsize: int = 32) -> None:
        self._q: queue.Queue[DetectedBurst] = queue.Queue(maxsize=int(maxsize))
        self.dropped_count: int = 0

    def put_nowait(self, burst: DetectedBurst) -> bool:
        try:
            self._q.put_nowait(burst)
            return True
        except queue.Full:
            self.dropped_count += 1
            return False

    def get(self, timeout: Optional[float] = None) -> Optional[DetectedBurst]:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def qsize(self) -> int:
        return self._q.qsize()
