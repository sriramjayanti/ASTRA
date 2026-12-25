"""Core interfaces for ASTRA plug-in protocol decoders."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np


@dataclass
class SignalContext:
    """Normalized signal input passed to every protocol decoder plugin."""

    samples: np.ndarray
    sample_rate_hz: float
    is_complex: bool = False
    center_freq_hz: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_array(
        cls,
        samples: np.ndarray,
        sample_rate_hz: float,
        center_freq_hz: Optional[float] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "SignalContext":
        arr = np.asarray(samples)
        if arr.ndim == 2 and arr.shape[1] == 2:
            arr = (arr[:, 0] + 1j * arr[:, 1]).astype(np.complex64)
        is_c = bool(np.iscomplexobj(arr))
        arr = arr.astype(np.complex64 if is_c else np.float32, copy=False)
        return cls(
            samples=arr,
            sample_rate_hz=float(sample_rate_hz),
            is_complex=is_c,
            center_freq_hz=center_freq_hz,
            metadata=dict(metadata or {}),
        )

    def as_real_audio(self) -> np.ndarray:
        """Return a real-valued float32 waveform (taking real part if complex)."""
        x = np.real(self.samples).astype(np.float32, copy=False)
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        return (x / peak) if peak > 1e-12 else x

    def as_complex_baseband(self) -> np.ndarray:
        """Return complex64 signal (using Hilbert analytic signal if input is real)."""
        if self.is_complex:
            z = self.samples.astype(np.complex64, copy=False)
        else:
            from scipy import signal as sp_signal

            z = sp_signal.hilbert(self.samples.astype(np.float32)).astype(np.complex64)
        peak = float(np.max(np.abs(z))) if z.size else 0.0
        return (z / peak) if peak > 1e-12 else z


@dataclass
class DecodeResult:
    """Standardized output returned by any protocol decoder plugin."""

    protocol: str
    decoded_text: str
    confidence: float
    verified_crc: bool = False
    status: str = "ESTIMATED_UNVERIFIED"
    detected_params: Dict[str, Any] = field(default_factory=dict)
    raw_bits: str = ""
    warnings: List[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return bool(self.decoded_text.strip()) and self.confidence >= 0.25

    def to_dict(self) -> Dict[str, Any]:
        return {
            "protocol": self.protocol,
            "decoded_text": self.decoded_text,
            "confidence": round(float(self.confidence), 4),
            "verified_crc": bool(self.verified_crc),
            "status": self.status,
            "detected_params": self.detected_params,
            "raw_bit_count": len(self.raw_bits),
            "warnings": list(self.warnings),
            "success": self.success,
        }


class ProtocolDecoder(ABC):
    """Abstract base class for every ASTRA protocol decoder plug-in."""

    name: str = "unknown"
    description: str = ""
    family: str = "unknown"
    supports_crc: bool = False

    @abstractmethod
    def decode(self, ctx: SignalContext) -> DecodeResult:
        """Attempt to detect and decode this protocol from the signal context."""

    def can_attempt(self, ctx: SignalContext) -> bool:
        """Lightweight guard to skip obviously invalid inputs."""
        return ctx.samples.size >= 256 and ctx.sample_rate_hz > 0.0
