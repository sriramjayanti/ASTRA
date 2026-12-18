"""Base data contracts for streaming RF signal sources."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, Optional
import numpy as np


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class IQChunk:
    """A contiguous block of complex baseband IQ samples from a source."""

    samples: np.ndarray
    sample_rate_hz: float
    center_freq_hz: float
    source_id: str
    chunk_index: int = 0
    timestamp_utc: str = field(default_factory=utc_now_iso)
    metadata: Dict[str, Any] = field(default_factory=dict)


class SignalSource(ABC):
    """Abstract receive-only IQ stream source."""

    @abstractmethod
    def stream_chunks(self, max_chunks: Optional[int] = None) -> Iterator[IQChunk]:
        """Yields IQChunk objects until stopped or max_chunks reached."""

    def close(self) -> None:
        """Releases underlying network or file resources."""
        return None
