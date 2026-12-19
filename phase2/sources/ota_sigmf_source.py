"""
Declared HTTPS SigMF (IQEngine / SatNOGS) & Local OTA IQ/WAV Replay Source.

Supports:
1. Fetching declared SigMF (.sigmf-meta + .sigmf-data) over HTTPS with local
   caching under data/ota_cache/ for offline demo resilience.
2. Replaying local .sigmf-data, .wav, .iq, .bin, or .npy captures in chunks
   without manual cropping.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Dict, Iterator, Optional
import numpy as np

from astra_cli.analyze import load_iq_file
from .base import IQChunk, SignalSource


PRESET_R1_TRANSMISSIONS: Dict[str, Dict[str, Any]] = {
    "kiwisdr_rtty_navtex": {
        "label": "KiwiSDR RTTY / NAVTEX (2-FSK, 518 kHz / 14.085 MHz)",
        "transport": "kiwisdr_wss",
        "freq_khz": 14085.0,
        "sample_rate_hz": 12000.0,
        "expected_family": "FSK",
    },
    "kiwisdr_ft8_psk31": {
        "label": "KiwiSDR FT8 / PSK31 (14.074 / 14.070 MHz)",
        "transport": "kiwisdr_wss",
        "freq_khz": 14074.0,
        "sample_rate_hz": 12000.0,
        "expected_family": "PSK",
    },
    "sigmf_433_ism_satnogs": {
        "label": "Declared HTTPS SigMF (433 MHz ISM / SatNOGS Beacon)",
        "transport": "https_sigmf",
        "center_freq_hz": 433_920_000.0,
        "expected_family": "OOK/FSK/BPSK",
    },
}


class DeclaredOTASource(SignalSource):
    """
    Replays a local IQ/WAV/SigMF capture or fetches a declared HTTPS SigMF
    capture into a local cache and streams it in fixed-size IQChunks.
    """

    def __init__(
        self,
        file_path: Optional[Path] = None,
        sigmf_meta_url: Optional[str] = None,
        sigmf_data_url: Optional[str] = None,
        cache_dir: Optional[Path] = None,
        sample_rate_hint: float = 192000.0,
        center_freq_hz: float = 0.0,
        source_id: str = "declared_ota",
        chunk_samples: int = 8192,
        pace_realtime: bool = False,
    ) -> None:
        self.file_path = Path(file_path) if file_path else None
        self.sigmf_meta_url = sigmf_meta_url
        self.sigmf_data_url = sigmf_data_url
        self.cache_dir = Path(cache_dir) if cache_dir else Path("data/ota_cache")
        self.sample_rate_hint = float(sample_rate_hint)
        self.center_freq_hz = float(center_freq_hz)
        self.source_id = str(source_id)
        self.chunk_samples = int(chunk_samples)
        self.pace_realtime = bool(pace_realtime)
        self._closed = False

    def _resolve_local_file(self) -> Path:
        if self.file_path is not None and self.file_path.is_file():
            return self.file_path

        if self.sigmf_meta_url and self.sigmf_data_url:
            import httpx

            self.cache_dir.mkdir(parents=True, exist_ok=True)
            meta_dst = self.cache_dir / f"{self.source_id}.sigmf-meta"
            data_dst = self.cache_dir / f"{self.source_id}.sigmf-data"
            try:
                with httpx.Client(timeout=15.0, follow_redirects=True) as client:
                    r_meta = client.get(self.sigmf_meta_url)
                    r_meta.raise_for_status()
                    meta_dst.write_bytes(r_meta.content)

                    r_data = client.get(self.sigmf_data_url)
                    r_data.raise_for_status()
                    data_dst.write_bytes(r_data.content)
            except Exception:
                if data_dst.is_file():
                    return data_dst
                raise
            return data_dst

        raise FileNotFoundError(f"No valid local OTA file or SigMF URLs provided for {self.source_id}")

    def stream_chunks(self, max_chunks: Optional[int] = None) -> Iterator[IQChunk]:
        target = self._resolve_local_file()
        iq, fs = load_iq_file(target, sample_rate_hint=self.sample_rate_hint)

        cf_hz = self.center_freq_hz
        meta_path = target.with_suffix(".sigmf-meta")
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                caps = meta.get("captures", [])
                if caps and "core:frequency" in caps[0]:
                    cf_hz = float(caps[0]["core:frequency"])
            except Exception:
                pass

        n = len(iq)
        idx = 0
        for start in range(0, n, self.chunk_samples):
            if self._closed or (max_chunks is not None and idx >= max_chunks):
                break
            chunk_iq = iq[start : start + self.chunk_samples]
            if len(chunk_iq) == 0:
                break
            yield IQChunk(
                samples=chunk_iq.astype(np.complex64, copy=False),
                sample_rate_hz=float(fs),
                center_freq_hz=cf_hz,
                source_id=self.source_id,
                chunk_index=idx,
                metadata={"transport": "declared_ota", "file": target.name},
            )
            idx += 1
            if self.pace_realtime:
                time.sleep(len(chunk_iq) / max(1.0, float(fs)))

    def close(self) -> None:
        self._closed = True
