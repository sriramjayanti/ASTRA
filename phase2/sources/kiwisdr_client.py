"""
Live KiwiSDR WebSocket (wss://) IQ Stream Source (Receive-Only).

Connects to public KiwiSDR nodes in IQ mode (`mod=iq`, 12 kHz baseband)
for HF digital transmissions (e.g., RTTY/NAVTEX 518 kHz / 14.085 MHz,
PSK31 14.070 MHz, FT8 14.074 MHz), with optional automatic fallback to a
local declared OTA capture if hall Wi-Fi drops.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path
import struct
import time
from typing import Any, Dict, Iterator, Optional
import numpy as np

from .base import IQChunk, SignalSource


def parse_kiwi_snd_packet(payload: bytes) -> Optional[np.ndarray]:
    """
    Parses a KiwiSDR binary SND frame into complex64 IQ samples.

    KiwiSDR SND header layout (little-endian after 3-byte 'SND' tag):
      - bytes 0..3: b'SND'
      - byte  3:    flags (bit 0..7)
      - bytes 4..8: sequence (uint32)
      - bytes 8..10: smeter (uint16)
      - bytes 10..: big-endian int16 interleaved I, Q samples (in mod=iq)
    """
    if len(payload) < 14 or payload[:3] != b"SND":
        return None
    pcm_bytes = payload[10:]
    n_int16 = len(pcm_bytes) // 2
    # Need even count of int16 for I/Q pairs
    n_pairs = n_int16 // 2
    if n_pairs <= 0:
        return None
    raw = np.frombuffer(pcm_bytes[: n_pairs * 4], dtype=">i2").astype(np.float32) / 32768.0
    iq = raw[0::2] + 1j * raw[1::2]
    return iq.astype(np.complex64)


@dataclass
class KiwiSDRConfig:
    host: str
    port: int = 8073
    use_tls: bool = True
    freq_khz: float = 14074.0
    mode: str = "iq"
    low_cut_hz: int = -3000
    high_cut_hz: int = 3000
    sample_rate_hz: float = 12000.0
    password: str = "#"
    timeout_s: float = 8.0
    source_id: str = "kiwisdr_live"


class KiwiSDRStreamSource(SignalSource):
    """
    Receive-only KiwiSDR wss:// IQ streamer with optional OTA fallback.
    """

    def __init__(
        self,
        config: KiwiSDRConfig,
        fallback_ota_path: Optional[Path] = None,
        fallback_sample_rate_hz: Optional[float] = None,
        chunk_samples: int = 4096,
    ) -> None:
        self.config = config
        self.fallback_ota_path = Path(fallback_ota_path) if fallback_ota_path else None
        self.fallback_sample_rate_hz = fallback_sample_rate_hz
        self.chunk_samples = int(chunk_samples)
        self._closed = False

    def _build_ws_url(self) -> str:
        scheme = "wss" if self.config.use_tls else "ws"
        ts = int(time.time())
        return f"{scheme}://{self.config.host}:{self.config.port}/kiwi/{ts}/SND"

    async def _async_collect_chunks(self, max_chunks: int) -> list[IQChunk]:
        import websockets

        url = self._build_ws_url()
        chunks: list[IQChunk] = []
        buf = np.empty(0, dtype=np.complex64)
        idx = 0
        configured = False
        last_ka = time.monotonic()

        async with websockets.connect(url, open_timeout=self.config.timeout_s, close_timeout=2.0) as ws:
            await ws.send(f"SET auth t=kiwi p={self.config.password}")
            # KiwiSDR requires waiting for msg=cfg_loaded before applying IQ settings.
            # Sending SET before cfg_loaded closes the socket with 1005.
            while not self._closed and len(chunks) < max_chunks:
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=1.2)
                except asyncio.TimeoutError:
                    if not configured:
                        if time.monotonic() - last_ka > 9.0:
                            raise TimeoutError(f"KiwiSDR {self.config.host} did not send cfg_loaded")
                        continue
                    if time.monotonic() - last_ka > 4.0:
                        await ws.send("SET keepalive")
                        last_ka = time.monotonic()
                    continue
                if isinstance(raw, bytes):
                    if raw.startswith(b"MSG"):
                        if (not configured) and (b"cfg_loaded" in raw or b"audio_init" in raw):
                            await ws.send("SET compression=0")
                            await ws.send(f"SET AR OK in={int(self.config.sample_rate_hz)} out={int(self.config.sample_rate_hz)}")
                            await ws.send(
                                f"SET mod={self.config.mode} low_cut={self.config.low_cut_hz} "
                                f"high_cut={self.config.high_cut_hz} freq={self.config.freq_khz:.2f}"
                            )
                            await ws.send("SET agc=1 hang=0 thresh=-100 slope=6 decay=1000 manGain=50")
                            await ws.send("SET keepalive")
                            configured = True
                    elif raw.startswith(b"SND"):
                        iq = parse_kiwi_snd_packet(raw)
                        if iq is not None and len(iq) > 0:
                            buf = np.concatenate([buf, iq])
                            while len(buf) >= self.chunk_samples and len(chunks) < max_chunks:
                                chunks.append(
                                    IQChunk(
                                        samples=buf[: self.chunk_samples].copy(),
                                        sample_rate_hz=self.config.sample_rate_hz,
                                        center_freq_hz=self.config.freq_khz * 1000.0,
                                        source_id=self.config.source_id,
                                        chunk_index=idx,
                                        metadata={"transport": "kiwisdr_ws", "host": self.config.host},
                                    )
                                )
                                idx += 1
                                buf = buf[self.chunk_samples :]
                if time.monotonic() - last_ka > 4.0:
                    try:
                        await ws.send("SET keepalive")
                    except Exception:
                        pass
                    last_ka = time.monotonic()
        if not configured:
            raise RuntimeError(f"KiwiSDR {self.config.host} did not reach IQ mode (cfg_loaded handshake failed)")
        return chunks

    def stream_chunks(self, max_chunks: Optional[int] = None) -> Iterator[IQChunk]:
        target_chunks = int(max_chunks or 8)
        try:
            collected = asyncio.run(self._async_collect_chunks(target_chunks))
            for ch in collected:
                if self._closed:
                    break
                yield ch
            return
        except Exception as exc:
            if self.fallback_ota_path is None or not self.fallback_ota_path.is_file():
                raise RuntimeError(f"KiwiSDR stream failed ({self.config.host}): {exc}") from exc

            from .ota_sigmf_source import DeclaredOTASource

            fb = DeclaredOTASource(
                file_path=self.fallback_ota_path,
                sample_rate_hint=self.fallback_sample_rate_hz or self.config.sample_rate_hz,
                center_freq_hz=self.config.freq_khz * 1000.0,
                source_id=f"{self.config.source_id}_ota_fallback",
                chunk_samples=self.chunk_samples,
            )
            for ch in fb.stream_chunks(max_chunks=target_chunks):
                ch.metadata["fallback_used"] = True
                yield ch

    def close(self) -> None:
        self._closed = True
