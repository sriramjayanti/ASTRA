"""Thread-safe circular complex64 IQ ring buffer."""

from __future__ import annotations

import threading
import numpy as np


class IQRingBuffer:
    """Fixed-capacity circular buffer for complex64 IQ samples."""

    def __init__(self, capacity_samples: int = 262_144) -> None:
        if capacity_samples <= 0:
            raise ValueError("capacity_samples must be positive")
        self.capacity = int(capacity_samples)
        self._buf = np.zeros(self.capacity, dtype=np.complex64)
        self._write_pos = 0
        self._count = 0
        self._total_written = 0
        self._lock = threading.Lock()

    def write(self, samples: np.ndarray) -> int:
        arr = np.asarray(samples, dtype=np.complex64).ravel()
        n = len(arr)
        if n == 0:
            return 0
        with self._lock:
            if n >= self.capacity:
                self._buf[:] = arr[-self.capacity :]
                self._write_pos = 0
                self._count = self.capacity
            else:
                end = self._write_pos + n
                if end <= self.capacity:
                    self._buf[self._write_pos : end] = arr
                else:
                    first = self.capacity - self._write_pos
                    self._buf[self._write_pos :] = arr[:first]
                    self._buf[: n - first] = arr[first:]
                self._write_pos = end % self.capacity
                self._count = min(self.capacity, self._count + n)
            self._total_written += n
        return n

    def read_latest(self, n_samples: int) -> np.ndarray:
        with self._lock:
            k = min(int(n_samples), self._count)
            if k <= 0:
                return np.empty(0, dtype=np.complex64)
            start = (self._write_pos - k) % self.capacity
            if start < self._write_pos:
                return self._buf[start : self._write_pos].copy()
            return np.concatenate([self._buf[start:], self._buf[: self._write_pos]]).copy()

    @property
    def total_written(self) -> int:
        with self._lock:
            return self._total_written

    @property
    def available(self) -> int:
        with self._lock:
            return self._count
