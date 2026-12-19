"""
ASTRA R1 Mentor Demo Engine - honest live / recorded-OTA streaming burst triage.

PUBLIC API (stable; consumed by scripts/run_r1_mentor_demo.py and astra_gui/src/mentor):

Classification constants (every input is labelled with exactly one of these):
    CLASSIFICATION_LIVE_SDR               = "LIVE SDR"              (real live RF from an SDR)
    CLASSIFICATION_RECORDED_OTA_REPLAY    = "RECORDED OTA REPLAY"   (real off-air recording replayed)
    CLASSIFICATION_SYNTHETIC_TEST_CAPTURE = "SYNTHETIC TEST CAPTURE" (synthetic test signal; NOT real OTA)

Source descriptions:
    SourceSpec dataclass + factories:
        make_recorded_ota_spec(...)              -> real OTA recording (paced replay)
        make_wav_file_spec(...)                  -> local WAV IQ file (RECORDED OTA REPLAY unless under test dirs)
        make_iq_file_spec(...)                   -> local .iq/.bin/.npy IQ file (RECORDED OTA REPLAY)
        make_sigmf_capture_spec(...)             -> local/HTTPS SigMF capture (RECORDED OTA REPLAY)
        make_synthetic_test_capture_spec(...)    -> synthetic test capture (SYNTHETIC TEST CAPTURE)
        make_live_sdr_spec(provider="kiwisdr"|"rtl", ...) -> real live SDR feed (LIVE SDR)
        source_spec_from_dict(d)                 -> rebuild a SourceSpec from JSON (used by the UI)
        load_ota_manifest(path=None)             -> recordings/ota/manifest.json
        default_r1_source_specs(...)             -> 3 real OTA specs from the manifest + 1 separate synthetic spec
    Safety: a path under test_signals/ or full_verification_suite/ is always forced to
    SYNTHETIC TEST CAPTURE even if a caller mislabels it.  A live_sdr spec is always LIVE SDR.

Engine entry points:
    R1StreamingTriageEngine(device="cpu", top_k=3, root=None)
        .warmup() -> dict                       # pre-loads 1D/2D/RF/SymbolRate models once
        .probe_live_sdr(...) -> dict            # RTL-SDR (module/tool/USB) + optional KiwiSDR IQ probe
        .run_source(spec, progress_callback=None) -> dict   # run ONE source (safe inside a QThread)
        .run_sources(specs, progress_callback=None) -> list[dict]
    Module level:
        run_r1_demo(specs=None, manifest_path=None, device="cpu", include_synthetic=True,
                    progress_callback=None, root=None, probe_kiwisdr=True, kiwisdr_hosts=None,
                    run_live_sdr_probe=False) -> dict      # full artifact (schema r1_mentor_demo_v1)
        write_measurements_json(artifact, output_path) -> str
        render_waveform_png(artifact, output_path) -> str

Progress callback: cb(event: dict).  Events:
    {"event":"source_start","source_id","source_index","source_total"}
    {"event":"chunk","source_id","chunks_processed","samples_processed","capture_fraction"}
    {"event":"burst_detected","source_id","burst_id","burst_index","start_ms","end_ms"}
    {"event":"burst_triaged","source_id","burst_id","estimated_modulation","capture_completion_to_triage_ms","within_10s_sla"}
    {"event":"source_done","source_id","bursts_detected","bursts_triaged","elapsed_s"}
    {"event":"done","sources":n,"elapsed_s":...}
Callbacks fire from the producer/consumer worker threads; in Qt emit a signal from the
callback (signal emission is thread-safe) instead of touching widgets directly.
run_source() is serialised by an internal re-entrant lock; use one engine per QThread.

Streaming pipeline (all real, no simulation):
    DeclaredOTASource / live SDR -> IQChunk -> IQRingBuffer.write -> StreamingBurstDetector.feed
      -> BoundedBurstQueue (real producer/consumer queue) -> consumer thread:
         RapidTriageEngine.triage_burst (SignalInvestigation DSP -> RF family -> ASTRAFusionEngine
         multi-window 1D ResNet + 2D Spectrogram CNN + fusion -> SymbolRateEstimator XGBoost)
         -> direct ASTRAFusionEngine.predict_1d_only / predict_2d_only on the first triage window
         -> triage card + per-branch evidence.
    Recorded OTA replay is paced to the original capture rate by sleeping until each chunk's
    captured end time (t0 + end_sample / sample_rate).  Capture completion for a burst is the
    scheduled/observed arrival time of the burst's LAST sample (not end of file).

Latency semantics (per burst, in `timing`):
    burst_arrival       = when the burst's first sample was captured
    capture_completion  = when the burst's last sample was captured
    detection           = when StreamingBurstDetector emitted the burst (after hangover / max length)
    queue_entry         = when the burst was put on BoundedBurstQueue
    analysis_start      = when the consumer worker dequeued it and started triage
    dsp_completion      = when SignalInvestigationEngine.investigate returned
    ml_completion       = when hypotheses (RF + fusion + symbol-rate) were written back
    triage_ready        = when RapidTriageEngine.triage_burst returned the triage card
    evidence_ready      = when the direct 1D/2D branch evidence pass finished
    queue_wait_ms       = analysis_start - queue_entry
    dsp_latency_ms      = dsp_completion - analysis_start
    model_latency_ms    = ml_completion - dsp_completion (RF + fusion + symbol-rate, real inference)
    capture_completion_to_triage_ms = triage_ready - capture_completion (queue-inclusive, primary R1.3 metric)
    capture_completion_to_evidence_ms = evidence_ready - capture_completion
    arrival_to_triage_ms = triage_ready - burst_arrival
    within_10s_sla      = both capture_completion_to_triage_ms and capture_completion_to_evidence_ms <= 10000

Artifact: outputs/mentor_demo/r1_measurements.json, schema_version "r1_mentor_demo_v1".
Top-level keys: schema_version, run_id, generated_at_utc, classification_labels, environment,
live_reception, transmission_slots, source_index, sources, synthetic_reference, latency_stats,
requirements (R1.1-R1.4), limitations, artifacts.
Per-source keys: source_id, transmission_slot, label, classification, source_type, is_live_rf,
is_synthetic, description, provenance, input, status, streaming, detector, signal, queue_rows,
bursts, triage_cards, summary.
Per-burst keys: burst_id, source_id, capture_id, burst_index, status, emission, timing, triage,
triage_card, model_evidence, queue.
`triage` is RapidTriageEngine's TriageResult.to_dict(); `triage_card.within_10s_sla` is the
end-to-end (capture-completion to triage) verdict, while `triage.within_10s_sla` is the legacy
compute-only flag from TriageResult.
No dataset metadata or ground-truth labels are used for any prediction.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import platform
import queue as _queue_mod
import shutil
import struct
import subprocess
import sys
import threading
import time
import warnings
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from phase2.sources.base import IQChunk
from phase2.sources.kiwisdr_client import parse_kiwi_snd_packet
from phase2.sources.ota_sigmf_source import DeclaredOTASource
from phase2.streaming.burst_queue import BoundedBurstQueue, DetectedBurst, StreamingBurstDetector
from phase2.streaming.ring_buffer import IQRingBuffer
from phase2.triage.rapid_triage import RapidTriageEngine

ROOT = Path(__file__).resolve().parents[2]

SCHEMA_VERSION = "r1_mentor_demo_v1"
CLASSIFICATION_LIVE_SDR = "LIVE SDR"
CLASSIFICATION_RECORDED_OTA_REPLAY = "RECORDED OTA REPLAY"
CLASSIFICATION_SYNTHETIC_TEST_CAPTURE = "SYNTHETIC TEST CAPTURE"
VALID_CLASSIFICATIONS = (
    CLASSIFICATION_LIVE_SDR,
    CLASSIFICATION_RECORDED_OTA_REPLAY,
    CLASSIFICATION_SYNTHETIC_TEST_CAPTURE,
)
CLASSIFICATION_LABELS = {
    CLASSIFICATION_LIVE_SDR: "Real live RF reception from an SDR (RTL-SDR / KiwiSDR).",
    CLASSIFICATION_RECORDED_OTA_REPLAY: "Genuine off-air recording replayed through the streaming pipeline; NOT live RF.",
    CLASSIFICATION_SYNTHETIC_TEST_CAPTURE: "Synthetic test capture; NOT real OTA and never counted as a real transmission.",
}
SOURCE_KINDS = (
    "live_sdr",
    "recorded_ota_replay",
    "wav_file",
    "iq_file",
    "sigmf_capture",
    "synthetic_test_capture",
)
RECORDED_KINDS = {"recorded_ota_replay", "wav_file", "iq_file", "sigmf_capture"}
DEFAULT_DETECTOR = {
    "threshold_db": 3.0,
    "min_burst_samples": 2048,
    "max_burst_samples": 65536,
    "hangover_chunks": 1,
    "chunk_samples": 8192,
    "max_bursts": 12,
}
DEFAULT_KIWISDR_CANDIDATES: List[Tuple[str, int, float]] = [
    ("kiwisdr.owdjim.gen.nz", 8073, 14074.0),
    ("thomas0177.ddns.net", 8074, 14074.0),
]
DEFAULT_LIVE_TRANSMISSION_PLAN: List[Dict[str, Any]] = [
    {"freq_khz": 14074.0, "label": "LIVE KiwiSDR 14.074 MHz - 20m FT8 / digital", "slot": "L1", "seconds": 8.0},
    {"freq_khz": 10000.0, "label": "LIVE KiwiSDR 10.000 MHz - WWV time/frequency beacon (30m)", "slot": "L2", "seconds": 8.0},
    {"freq_khz": 15000.0, "label": "LIVE KiwiSDR 15.000 MHz - WWV time/frequency beacon (19m)", "slot": "L3", "seconds": 8.0},
]
# 8 s per live capture keeps arrival->triage within the 10 s triage target even for a continuous
# fallback block; with max_burst_samples=131072 (~10.9 s at 12 kHz) an 8 s continuous live capture
# is emitted as one real block at end-of-stream (capture completion = last captured sample).
# Frequencies were chosen after a real spectral activity scan of the probed KiwiSDR
# (14074: mean -14.9 dBFS, 22.6 dB narrowband peak prominence; 10000: -11.2 dBFS, 21.1 dB;
# 15000: -17.7 dBFS, 15.2 dB). 7.074 MHz stalled at 4096 samples during the scan and was excluded.
CHECKPOINT_FILES = [
    "checkpoints/astra_resnet1d_v2.pt",
    "checkpoints/astra_spectrogram_cnn_v2.pt",
    "checkpoints/symbol_rate_ranker.joblib",
    "checkpoints/random_forest_support.joblib",
]
R1_REQUIREMENT_TITLES = {
    "R1.1": "Low-cost SDR or declared recorded OTA feeds ASTRA in near real time",
    "R1.2": "Automatic burst detection with visible processing queue (no manual cropping)",
    "R1.3": "Each burst shows modulation, symbol rate, CFO and SNR within 10 s (queue-inclusive latency)",
    "R1.4": "At least 3 different real transmissions processed live",
}


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stamp() -> Tuple[float, str]:
    return time.perf_counter(), _utc_now_iso()


def _jsonable(obj: Any) -> Any:
    """Recursively convert numpy / Path values into JSON-serialisable Python objects."""
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, float):
        if obj != obj or obj in (float("inf"), float("-inf")):
            return None
        return obj
    return obj


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk_size), b""):
            h.update(block)
    return h.hexdigest()


def _rel_path(path: Optional[Path], root: Path) -> Optional[str]:
    if path is None:
        return None
    try:
        return Path(path).resolve().relative_to(root.resolve()).as_posix()
    except Exception:
        return str(path)


def _round(value: Any, ndigits: int = 3) -> Optional[float]:
    if value is None:
        return None
    try:
        return round(float(value), ndigits)
    except Exception:
        return None


def _ms(later: Optional[float], earlier: Optional[float]) -> Optional[float]:
    if later is None or earlier is None:
        return None
    return round((float(later) - float(earlier)) * 1000.0, 2)


def _stats(values: Sequence[Optional[float]]) -> Dict[str, Any]:
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return {"count": 0, "min_ms": None, "mean_ms": None, "median_ms": None, "p95_ms": None, "max_ms": None}
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(len(vals)),
        "min_ms": round(float(np.min(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "median_ms": round(float(np.median(arr)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "max_ms": round(float(np.max(arr)), 2),
    }


def _emit(callback: Optional[Callable[[Dict[str, Any]], None]], event: Dict[str, Any]) -> None:
    if callback is None:
        return
    try:
        callback(event)
    except Exception:
        # Progress callbacks must never break acquisition / triage.
        pass


def _find_chunk(chunk_log: List[Dict[str, Any]], sample_index: int) -> Optional[Dict[str, Any]]:
    """Return the chunk_log entry containing sample_index (assumes contiguous logs)."""
    if not chunk_log:
        return None
    if sample_index < 0:
        return chunk_log[0]
    for entry in chunk_log:
        if entry["start_sample"] <= sample_index < entry["end_sample"]:
            return entry
    return chunk_log[-1]


def _burst_capture_times(
    burst: DetectedBurst,
    chunk_log: List[Dict[str, Any]],
    fs: float,
) -> Tuple[float, float]:
    """Interpolate (arrival, capture_completion) monotonic times from the chunk timeline."""
    c_start = _find_chunk(chunk_log, int(burst.start_sample))
    c_end = _find_chunk(chunk_log, max(int(burst.start_sample), int(burst.end_sample) - 1))
    if c_start is None or c_end is None:
        now = time.perf_counter()
        return now, now

    def _interp(entry: Dict[str, Any], sample: int) -> float:
        c0 = float(entry.get("capture_start_mono", entry.get("process_start_mono", 0.0)))
        c1 = float(entry.get("capture_end_mono", entry.get("process_end_mono", c0)))
        lo = int(entry["start_sample"])
        hi = int(entry["end_sample"])
        frac = 0.0 if hi <= lo else float(np.clip((sample - lo) / float(hi - lo), 0.0, 1.0))
        return c0 + frac * (c1 - c0)

    arrival = _interp(c_start, int(burst.start_sample))
    completion = _interp(c_end, int(burst.end_sample))
    if completion < arrival:
        completion = arrival
    return float(arrival), float(completion)


# ---------------------------------------------------------------------------
# Source specification
# ---------------------------------------------------------------------------

@dataclass
class SourceSpec:
    """Declarative description of one R1 input source (file, recorded OTA, synthetic or live SDR)."""

    source_id: str
    label: str
    kind: str = "recorded_ota_replay"
    classification: Optional[str] = None
    path: Optional[Path] = None
    center_freq_hz: Optional[float] = None
    sample_rate_hz: Optional[float] = None
    chunk_samples: int = 8192
    threshold_db: float = 3.0
    min_burst_samples: int = 2048
    max_burst_samples: int = 65536
    hangover_chunks: int = 1
    pace_realtime: bool = True
    max_bursts: int = 12
    max_duration_s: Optional[float] = None
    transmission_slot: Optional[str] = None
    description: str = ""
    recording_device: str = ""
    recording_date: str = ""
    source_url: str = ""
    source_page_url: str = ""
    license: str = ""
    attribution: str = ""
    notes: str = ""
    provenance: Dict[str, Any] = field(default_factory=dict)
    # Live SDR options
    provider: str = "rtl"  # "rtl" | "kiwisdr"
    kiwi_host: str = ""
    kiwi_port: int = 8073
    kiwi_freq_khz: float = 0.0
    kiwi_use_tls: bool = False
    rtl_freq_hz: float = 0.0
    rtl_gain: Optional[float] = None
    rtl_sample_rate_hz: float = 2_400_000.0

    def to_dict(self) -> Dict[str, Any]:
        d = dict(self.__dict__)
        d["path"] = str(self.path) if self.path is not None else None
        return _jsonable(d)


def _infer_classification(kind: str, path: Optional[Path], root: Path) -> str:
    k = str(kind or "").lower()
    if k == "live_sdr":
        return CLASSIFICATION_LIVE_SDR
    if k == "synthetic_test_capture":
        return CLASSIFICATION_SYNTHETIC_TEST_CAPTURE
    if path is not None:
        try:
            rel = Path(path).resolve().relative_to(root.resolve())
            if rel.parts and rel.parts[0] in {"test_signals", "full_verification_suite"}:
                return CLASSIFICATION_SYNTHETIC_TEST_CAPTURE
        except Exception:
            pass
    if k in RECORDED_KINDS:
        return CLASSIFICATION_RECORDED_OTA_REPLAY
    return CLASSIFICATION_RECORDED_OTA_REPLAY


def _resolve_path(path: Any, root: Path) -> Optional[Path]:
    if path is None or path == "":
        return None
    p = Path(path)
    if not p.is_absolute():
        p = root / p
    return p


def make_recorded_ota_spec(
    source_id: str,
    label: str,
    path: Any,
    **kwargs: Any,
) -> SourceSpec:
    """Real off-air (OTA) recording replayed through the streaming pipeline (RECORDED OTA REPLAY)."""
    defaults = dict(kind="recorded_ota_replay", classification=CLASSIFICATION_RECORDED_OTA_REPLAY,
                    pace_realtime=True, description="Genuine recorded over-the-air capture replayed in chunks.")
    defaults.update(kwargs)
    return SourceSpec(source_id=str(source_id), label=str(label), path=Path(path), **defaults)


def make_wav_file_spec(source_id: str, label: str, path: Any, **kwargs: Any) -> SourceSpec:
    """Local WAV IQ capture.  Under test dirs it is forced to SYNTHETIC TEST CAPTURE."""
    defaults = dict(kind="wav_file", pace_realtime=True)
    defaults.update(kwargs)
    return SourceSpec(source_id=str(source_id), label=str(label), path=Path(path), **defaults)


def make_iq_file_spec(source_id: str, label: str, path: Any, **kwargs: Any) -> SourceSpec:
    defaults = dict(kind="iq_file", pace_realtime=True)
    defaults.update(kwargs)
    return SourceSpec(source_id=str(source_id), label=str(label), path=Path(path), **defaults)


def make_sigmf_capture_spec(source_id: str, label: str, path: Any, **kwargs: Any) -> SourceSpec:
    defaults = dict(kind="sigmf_capture", pace_realtime=True)
    defaults.update(kwargs)
    return SourceSpec(source_id=str(source_id), label=str(label), path=Path(path), **defaults)


def make_synthetic_test_capture_spec(
    path: Any,
    source_id: str = "synthetic_2fsk_test",
    label: str = "Synthetic 2-FSK test capture (ASTRA full_verification_suite, SNR 20 dB)",
    **kwargs: Any,
) -> SourceSpec:
    """Synthetic ASTRA test capture, always classified SYNTHETIC TEST CAPTURE."""
    defaults = dict(
        kind="synthetic_test_capture",
        classification=CLASSIFICATION_SYNTHETIC_TEST_CAPTURE,
        pace_realtime=True,
        max_bursts=4,
        description="SYNTHETIC ASTRA test capture (full_verification_suite) - NOT real OTA and not counted as a real transmission.",
        notes="Included only as a clearly separated synthetic reference to demonstrate honest labelling.",
    )
    defaults.update(kwargs)
    return SourceSpec(source_id=str(source_id), label=str(label), path=Path(path), **defaults)


def make_live_sdr_spec(
    source_id: str = "live_sdr_kiwisdr",
    label: str = "Live SDR capture",
    provider: str = "kiwisdr",
    **kwargs: Any,
) -> SourceSpec:
    """Live RF source: provider 'kiwisdr' (real internet SDR) or 'rtl' (attached RTL-SDR)."""
    defaults = dict(
        kind="live_sdr",
        classification=CLASSIFICATION_LIVE_SDR,
        pace_realtime=False,
        max_duration_s=3.5,
        max_bursts=4,
        chunk_samples=4096,
        max_burst_samples=32768,
        provider=str(provider).lower(),
        description="Live RF reception through an SDR feed.",
    )
    defaults.update(kwargs)
    return SourceSpec(source_id=str(source_id), label=str(label), **defaults)


def source_spec_from_dict(d: Dict[str, Any], root: Optional[Path] = None) -> SourceSpec:
    """Rebuild a SourceSpec from JSON produced by SourceSpec.to_dict() (tolerant to extra keys)."""
    root_path = Path(root) if root is not None else ROOT
    data = dict(d or {})
    path = data.get("path", data.get("file", data.get("file_path")))
    kind = str(data.get("kind", data.get("source_type", "") or "")).lower()
    if not kind:
        suffix = Path(str(path or "")).suffix.lower()
        if suffix == ".wav":
            kind = "wav_file"
        elif suffix in {".sigmf-data", ".sigmf-meta"}:
            kind = "sigmf_capture"
        elif suffix in {".iq", ".bin", ".npy"}:
            kind = "iq_file"
        else:
            kind = "recorded_ota_replay"
    classification = data.get("classification")
    if classification not in VALID_CLASSIFICATIONS:
        classification = _infer_classification(kind, _resolve_path(path, root_path), root_path)
    known = set(SourceSpec.__dataclass_fields__.keys())
    kwargs: Dict[str, Any] = {}
    for key in known:
        if key in data and key not in {"source_id", "label", "kind", "classification", "path"}:
            kwargs[key] = data[key]
    kwargs["kind"] = kind
    kwargs["classification"] = classification
    return SourceSpec(
        source_id=str(data.get("source_id") or "source"),
        label=str(data.get("label") or data.get("source_id") or "source"),
        path=_resolve_path(path, root_path),
        **kwargs,
    )


def load_ota_manifest(manifest_path: Optional[Any] = None, root: Optional[Path] = None) -> Dict[str, Any]:
    """Load recordings/ota/manifest.json (returns {} if absent)."""
    root_path = Path(root) if root is not None else ROOT
    p = _resolve_path(manifest_path, root_path) if manifest_path else root_path / "recordings" / "ota" / "manifest.json"
    if p is None or not Path(p).is_file():
        return {}
    return json.loads(Path(p).read_text(encoding="utf-8"))


def default_r1_source_specs(
    manifest_path: Optional[Any] = None,
    include_synthetic: bool = True,
    root: Optional[Path] = None,
) -> List[SourceSpec]:
    """
    Build the default R1 source list from the OTA provenance manifest:
      * 3 distinct real recorded OTA sources, slots A/B/C (RECORDED OTA REPLAY)
      * optionally 1 clearly separated synthetic test capture (SYNTHETIC TEST CAPTURE)
    """
    root_path = Path(root) if root is not None else ROOT
    manifest = load_ota_manifest(manifest_path=manifest_path, root=root_path)
    specs: List[SourceSpec] = []
    for entry in manifest.get("recordings", []):
        rec = dict(entry)
        rel = rec.get("file")
        extra = {
            "center_freq_note": rec.get("center_freq_note"),
            "sample_rate_note": rec.get("sample_rate_note"),
            "uploader": rec.get("uploader"),
            "upload_date": rec.get("upload_date"),
            "original_filename": rec.get("original_filename"),
            "original_archive_sha256": rec.get("original_archive_sha256"),
            "archive_url": rec.get("archive_url"),
            "archive_file": rec.get("archive_file"),
            "format": rec.get("format"),
            "expected_sha256": rec.get("sha256"),
            "real_ota": bool(rec.get("real_ota", True)),
        }
        specs.append(
            SourceSpec(
                source_id=str(rec.get("source_id")),
                label=str(rec.get("label") or rec.get("source_id")),
                kind="recorded_ota_replay",
                classification=CLASSIFICATION_RECORDED_OTA_REPLAY,
                path=_resolve_path(rel, root_path),
                center_freq_hz=rec.get("center_freq_hz"),
                sample_rate_hz=rec.get("sample_rate_hz"),
                transmission_slot=rec.get("transmission_slot"),
                description=str(rec.get("description") or ""),
                recording_device=str(rec.get("recording_device") or ""),
                recording_date=str(rec.get("recording_date") or ""),
                source_url=str(rec.get("source_url") or ""),
                source_page_url=str(rec.get("source_page_url") or ""),
                license=str(rec.get("license") or ""),
                attribution=str(rec.get("attribution") or ""),
                notes="Genuine recorded OTA replay (not live RF).",
                provenance=extra,
                **{k: v for k, v in DEFAULT_DETECTOR.items() if k in SourceSpec.__dataclass_fields__},
            )
        )
    if include_synthetic:
        synth_path = root_path / "full_verification_suite" / "2fsk_snr20db_v3.wav"
        specs.append(
            make_synthetic_test_capture_spec(
                synth_path,
                source_id="synthetic_2fsk_test",
                label="Synthetic 2-FSK test capture (ASTRA full_verification_suite, SNR 20 dB)",
                center_freq_hz=0.0,
                sample_rate_hz=200000.0,
                threshold_db=3.0,
                max_bursts=4,
            )
        )
    return specs


def _enforce_classification(spec: SourceSpec, root: Path) -> str:
    """Never allow a synthetic test file or live feed to be mislabelled."""
    kind = str(spec.kind or "").lower()
    if kind == "live_sdr":
        return CLASSIFICATION_LIVE_SDR
    if kind == "synthetic_test_capture":
        return CLASSIFICATION_SYNTHETIC_TEST_CAPTURE
    inferred = _infer_classification(kind, spec.path, root)
    if inferred == CLASSIFICATION_SYNTHETIC_TEST_CAPTURE:
        return CLASSIFICATION_SYNTHETIC_TEST_CAPTURE
    if spec.transmission_slot in {"A", "B", "C"} and kind in RECORDED_KINDS:
        return CLASSIFICATION_RECORDED_OTA_REPLAY
    if spec.classification in VALID_CLASSIFICATIONS and spec.classification != CLASSIFICATION_LIVE_SDR:
        return spec.classification
    return CLASSIFICATION_RECORDED_OTA_REPLAY


# ---------------------------------------------------------------------------
# File format probing / waveform previews / power accumulator
# ---------------------------------------------------------------------------

def _parse_wav_header(path: Path) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "rb") as f:
            head = f.read(12)
            if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
                return None
            out: Dict[str, Any] = {"format_tag": None, "format_name": "unknown", "channels": None,
                                   "sample_rate_hz": None, "bits_per_sample": None, "data_bytes": None}
            while True:
                hdr = f.read(8)
                if len(hdr) < 8:
                    break
                cid = hdr[:4]
                size = struct.unpack("<I", hdr[4:8])[0]
                if cid == b"fmt ":
                    body = f.read(size)
                    if len(body) >= 16:
                        tag, ch, rate, _byterate, _align, bits = struct.unpack("<HHIIHH", body[:16])
                        out.update({"format_tag": int(tag), "channels": int(ch), "sample_rate_hz": float(rate),
                                    "bits_per_sample": int(bits)})
                        if tag == 1:
                            out["format_name"] = "PCM int" if bits != 8 else "PCM uint8"
                        elif tag == 3:
                            out["format_name"] = "IEEE float"
                        else:
                            out["format_name"] = f"WAV format tag {tag}"
                elif cid == b"data":
                    out["data_bytes"] = int(size)
                    break
                else:
                    f.seek(size + (size & 1), 1)
            return out
    except Exception:
        return None


def _describe_format(path: Path) -> Tuple[str, Dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".wav":
        info = _parse_wav_header(path) or {}
        ch = info.get("channels") or 0
        bits = info.get("bits_per_sample") or 0
        rate = info.get("sample_rate_hz") or 0
        fname = info.get("format_name") or "WAV"
        kind = f"stereo {fname} {bits}-bit" if ch == 2 else f"{ch}-channel {fname} {bits}-bit"
        if ch == 2:
            kind += ", complex IQ (I=ch0, Q=ch1)"
        return f"WAV (RIFF): {kind}, {rate:g} Hz", info
    if suffix in {".sigmf-data", ".sigmf-meta"}:
        meta_path = path.with_suffix(".sigmf-meta")
        details: Dict[str, Any] = {}
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                g = meta.get("global", {})
                caps = meta.get("captures", [])
                details = {
                    "datatype": g.get("core:datatype"),
                    "sample_rate_hz": g.get("core:sample_rate") or (caps[0].get("core:sample_rate") if caps else None),
                    "center_freq_hz": caps[0].get("core:frequency") if caps else None,
                }
            except Exception:
                pass
        return f"SigMF capture ({details.get('datatype') or 'cf32_le'}), data + meta", details
    if suffix == ".npy":
        return "NumPy IQ array (.npy)", {}
    return f"Raw interleaved complex64 IQ ({suffix or 'no extension'}; float32 I/Q pairs)", {}


def _waveform_preview(samples: np.ndarray, fs: float, max_points: int = 800) -> Dict[str, Any]:
    iq = np.asarray(samples, dtype=np.complex64).ravel()
    n = len(iq)
    if n == 0:
        return {"sample_rate_hz": float(fs), "samples_total": 0, "preview_points": 0, "stride_samples": 0,
                "t_ms": [], "i": [], "q": [], "amplitude": []}
    stride = max(1, int(np.ceil(n / float(max_points))))
    idx = np.arange(0, n, stride)[:max_points]
    return {
        "sample_rate_hz": float(fs),
        "samples_total": int(n),
        "preview_points": int(len(idx)),
        "stride_samples": int(stride),
        "t_ms": [round(float(i) / fs * 1000.0, 2) for i in idx],
        "i": [round(float(v), 5) for v in iq.real[idx]],
        "q": [round(float(v), 5) for v in iq.imag[idx]],
        "amplitude": [round(float(v), 5) for v in np.abs(iq[idx])],
    }


class _PowerAccumulator:
    """Streaming power-vs-time accumulator (fixed-size blocks, no buffering of full capture)."""

    def __init__(self, fs: float, block_ms: float = 20.0) -> None:
        self.fs = float(fs)
        self.block_samples = max(64, int(round(self.fs * block_ms / 1000.0)))
        self.block_ms = self.block_samples / self.fs * 1000.0
        self._buf = np.empty(0, dtype=np.complex64)
        self._powers: List[float] = []

    def add(self, samples: np.ndarray) -> None:
        arr = np.asarray(samples, dtype=np.complex64).ravel()
        if len(arr) == 0:
            return
        if len(self._buf):
            arr = np.concatenate([self._buf, arr])
        n_blocks = len(arr) // self.block_samples
        if n_blocks > 0:
            blk = arr[: n_blocks * self.block_samples].reshape(n_blocks, self.block_samples)
            self._powers.extend(np.mean(np.abs(blk) ** 2, axis=1).astype(np.float64).tolist())
            self._buf = arr[n_blocks * self.block_samples :].copy()
        else:
            self._buf = arr.copy()

    def finalize(self) -> Dict[str, Any]:
        if len(self._buf) > 0:
            self._powers.append(float(np.mean(np.abs(self._buf) ** 2)))
            self._buf = np.empty(0, dtype=np.complex64)
        powers = np.asarray(self._powers, dtype=np.float64)
        db = 10.0 * np.log10(np.maximum(powers, 1e-15))
        return {
            "block_ms": round(self.block_ms, 3),
            "t_ms": [round((i + 0.5) * self.block_ms, 2) for i in range(len(db))],
            "power_dbfs": [round(float(v), 2) for v in db],
            "points": int(len(db)),
            "source": "streamed chunks (fixed-size power blocks computed during replay)",
        }


def _normalized_burst(iq: np.ndarray, profile: Any) -> np.ndarray:
    """Reproduce RapidTriageEngine's active-burst DC/RMS normalisation (for branch evidence)."""
    b0 = int(getattr(profile, "burst_start", 0) or 0)
    b1 = int(getattr(profile, "burst_end", len(iq)) or len(iq))
    if not (0 <= b0 < b1 <= len(iq)):
        sl = iq
    else:
        sl = iq[b0:b1]
    if len(sl) < 256:
        sl = iq
    sl = sl - np.mean(sl)
    rms = float(np.sqrt(np.mean(np.abs(sl) ** 2)) + 1e-12)
    return (sl / rms).astype(np.complex64)


def _normalized_window(iq: np.ndarray, profile: Any) -> np.ndarray:
    nrm = _normalized_burst(iq, profile)
    seg = nrm[:2048]
    if len(seg) < 2048:
        seg = np.pad(seg, (0, 2048 - len(seg)))
    return seg.astype(np.complex64, copy=False)


# ---------------------------------------------------------------------------
# Prediction summarisation helpers
# ---------------------------------------------------------------------------

def _topk_clean(items: Any, limit: int = 5) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for i, it in enumerate(list(items or [])[:limit]):
        if isinstance(it, dict):
            cls = it.get("class", it.get("class_name", it.get("label", "UNKNOWN")))
            prob = it.get("probability", it.get("prob", it.get("score", 0.0)))
            rank = it.get("rank", i + 1)
        else:
            cls = getattr(it, "class_name", getattr(it, "class", "UNKNOWN"))
            prob = getattr(it, "probability", 0.0)
            rank = i + 1
        out.append({"rank": int(rank), "class": str(cls), "probability": round(float(prob), 6)})
    return out


def _branch_summary(pred: Any, source: str, window_index: int = 0, window_len: int = 2048,
                    window_start: int = 0) -> Dict[str, Any]:
    return {
        "model_name": str(getattr(pred, "model_name", "")),
        "model_version": str(getattr(pred, "model_version", "")),
        "predicted_class": str(getattr(pred, "predicted_class", "UNKNOWN")),
        "confidence": round(float(getattr(pred, "confidence", 0.0)), 6),
        "top_k": _topk_clean(getattr(pred, "top_k", []), 5),
        "window_index": int(window_index),
        "window_start_sample": int(window_start),
        "window_end_sample": int(window_start + window_len),
        "source": source,
    }


def _mean_prob_dicts(dicts: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Mean of probability dictionaries across windows (missing classes count as 0)."""
    keys = set()
    for d in dicts:
        keys.update(str(k) for k in (d or {}).keys())
    if not keys:
        return {}
    acc = {k: 0.0 for k in keys}
    for d in dicts:
        for k, v in (d or {}).items():
            acc[str(k)] += float(v)
    n = max(1, len(dicts))
    return {k: v / n for k, v in acc.items()}


def _prob_dict_from_branch(pred: Any) -> Dict[str, float]:
    names = list(getattr(pred, "class_names", []) or [])
    vals = list(getattr(pred, "probabilities", []) or [])
    if names and vals and len(names) == len(vals):
        return {str(n): float(v) for n, v in zip(names, vals)}
    return {str(c.get("class", "UNKNOWN")): float(c.get("probability", 0.0))
            for c in _topk_clean(getattr(pred, "top_k", []), 5)}


def _force_rf_single_thread(rf_engine: Any) -> int:
    """Force n_jobs=1 on the RF support engine's sklearn forests.

    The Random Forest engine stores its forests under family_model.model / quality_model.model
    (and estimators_ for the multi-output quality classifier); RapidTriageEngine's n_jobs patch
    targets different attribute names.  Without this, sklearn/joblib spawns a thread pool via
    named pipes which fails under the Windows sandbox (PermissionError) and adds latency.
    """
    count = 0

    def _walk(obj: Any, depth: int = 0) -> None:
        nonlocal count
        if obj is None or depth > 5:
            return
        if hasattr(obj, "n_jobs"):
            try:
                obj.n_jobs = 1
                count += 1
            except Exception:
                pass
        for attr in ("model", "estimator", "estimators_", "family_model", "quality_model"):
            child = getattr(obj, attr, None)
            if child is None:
                continue
            if isinstance(child, (list, tuple)):
                for c in child:
                    _walk(c, depth + 1)
            elif hasattr(child, "__dict__"):
                _walk(child, depth + 1)

    _walk(rf_engine)
    return count


def _fusion_summary(pred: Any) -> Dict[str, Any]:
    return {
        "predicted_class": str(getattr(pred, "predicted_class", "UNKNOWN")),
        "confidence": round(float(getattr(pred, "confidence", 0.0)), 6),
        "status": str(getattr(pred, "status", "UNKNOWN")),
        "branch_agreement": bool(getattr(pred, "branch_agreement", False)),
        "confidence_margin": round(float(getattr(pred, "confidence_margin", 0.0)), 6),
        "probability_entropy": round(float(getattr(pred, "probability_entropy", 0.0)), 6),
        "fusion_mode": str(getattr(pred, "fusion_mode", "")),
        "fusion_weights": getattr(pred, "fusion_weights", None),
        "top_k": _topk_clean(getattr(pred, "top_k", []), 5),
        "unknown_reason": getattr(pred, "unknown_reason", None),
        "branch_evidence": getattr(pred, "branch_evidence", {}),
    }


def _symbol_rate_candidates(sr_res: Any, limit: int = 5) -> List[Dict[str, Any]]:
    raw = list(getattr(sr_res, "top_k", None) or getattr(sr_res, "top_candidates", []) or [])
    out: List[Dict[str, Any]] = []
    for i, c in enumerate(raw[:limit]):
        if isinstance(c, dict):
            out.append({
                "rank": int(c.get("rank", i + 1)),
                "rate_hz": round(float(c.get("rate_hz", c.get("symbol_rate_hz", c.get("baud", 0.0)))), 3),
                "samples_per_symbol": round(float(c.get("samples_per_symbol", 0.0)), 4),
                "score": round(float(c.get("score", c.get("probability", 0.0))), 4),
                "supported_by": c.get("supported_by"),
                "sources": c.get("sources"),
                "harmonic_ratio": c.get("harmonic_ratio"),
            })
        else:
            out.append({
                "rank": int(getattr(c, "rank", i + 1)),
                "rate_hz": round(float(getattr(c, "rate_hz", getattr(c, "symbol_rate_hz", 0.0))), 3),
                "samples_per_symbol": round(float(getattr(c, "samples_per_symbol", 0.0)), 4),
                "score": round(float(getattr(c, "score", 0.0)), 4),
                "supported_by": getattr(c, "supported_by", None),
                "sources": getattr(c, "sources", None),
                "harmonic_ratio": getattr(c, "harmonic_ratio", None),
            })
    return out


# ---------------------------------------------------------------------------
# KIWI-SDR live IQ source (waits for cfg_loaded before SET commands) + RTL-SDR source
# ---------------------------------------------------------------------------

class _KiwiSDRChunkSource:
    """Live KiwiSDR WebSocket IQ streamer with a correct cfg_loaded handshake.

    Yields IQChunk objects as SND frames arrive (real-time).  A background thread runs
    the asyncio loop so the caller can consume chunks synchronously.
    """

    def __init__(self, host: str, port: int = 8073, freq_khz: float = 14074.0,
                 chunk_samples: int = 4096, max_duration_s: float = 3.0,
                 use_tls: bool = False, timeout_s: float = 14.0,
                 source_id: str = "kiwisdr_live", sample_rate_hz: float = 12000.0) -> None:
        self.host = str(host)
        self.port = int(port)
        self.freq_khz = float(freq_khz)
        self.chunk_samples = int(chunk_samples)
        self.max_duration_s = float(max_duration_s)
        self.use_tls = bool(use_tls)
        self.timeout_s = float(timeout_s)
        self.source_id = str(source_id)
        self.sample_rate_hz = float(sample_rate_hz)
        self.scheme = "wss" if self.use_tls else "ws"
        self.stats: Dict[str, Any] = {
            "provider": "kiwisdr", "host": self.host, "port": self.port, "scheme": self.scheme,
            "freq_khz": self.freq_khz, "started_utc": _utc_now_iso(), "connected": False,
            "configured": False, "msg_received": 0, "frames_received": 0, "samples_received": 0,
            "iq_received": False, "chunks_emitted": 0, "error": None, "elapsed_s": None,
            "mean_power_dbfs": None, "url": "",
        }

    def stream_chunks(self, max_chunks: Optional[int] = None) -> Iterable[IQChunk]:
        q: "_queue_mod.Queue[Tuple[str, Any]]" = _queue_mod.Queue()
        stop = threading.Event()

        def runner() -> None:
            try:
                asyncio.run(self._run(q, stop, max_chunks))
            except Exception as exc:  # pragma: no cover - network dependent
                self.stats["error"] = f"{type(exc).__name__}: {exc}"
                q.put(("error", self.stats["error"]))
            finally:
                q.put(("done", None))

        th = threading.Thread(target=runner, name="kiwisdr-capture", daemon=True)
        th.start()
        while True:
            kind, payload = q.get()
            if kind == "done":
                break
            if kind == "error":
                raise RuntimeError(str(payload))
            if kind == "chunk":
                yield payload
        th.join(timeout=2.0)

    async def _run(self, q: Any, stop: threading.Event, max_chunks: Optional[int]) -> None:
        import websockets

        ts = int(time.time())
        url = f"{self.scheme}://{self.host}:{self.port}/kiwi/{ts}/SND"
        self.stats["url"] = url
        t0 = time.perf_counter()
        buf = np.empty(0, dtype=np.complex64)
        chunk_idx = 0
        sent = False
        capture_end = 0.0
        samples = 0
        pwr_sum = 0.0
        first_frame_mono: Optional[float] = None
        last_frame_mono: Optional[float] = None
        first_iq_utc: Optional[str] = None
        last_iq_utc: Optional[str] = None
        capture_started_utc: Optional[str] = None
        capture_ended_utc: Optional[str] = None
        fp_hasher = hashlib.sha256()
        fp_bytes = 0
        try:
            async with websockets.connect(url, open_timeout=min(6.0, self.timeout_s),
                                          close_timeout=1.0, max_size=1 << 22) as ws:
                self.stats["connected"] = True
                await ws.send("SET auth t=kiwi p=#")
                while not stop.is_set() and (time.perf_counter() - t0) < self.timeout_s:
                    if sent and time.perf_counter() >= capture_end:
                        break
                    try:
                        msg = await asyncio.wait_for(ws.recv(), timeout=1.2)
                    except asyncio.TimeoutError:
                        if not sent and (time.perf_counter() - t0) > 9.0:
                            break
                        continue
                    if not isinstance(msg, (bytes, bytearray)):
                        continue
                    raw = bytes(msg)
                    if raw.startswith(b"MSG"):
                        self.stats["msg_received"] += 1
                        if (not sent) and (b"cfg_loaded" in raw or b"audio_init" in raw):
                            await ws.send("SET compression=0")
                            await ws.send(f"SET AR OK in={int(self.sample_rate_hz)} out={int(self.sample_rate_hz)}")
                            await ws.send(f"SET mod=iq low_cut=-6000 high_cut=6000 freq={self.freq_khz:.2f}")
                            await ws.send("SET agc=1 hang=0 thresh=-100 slope=6 decay=1000 manGain=50")
                            await ws.send("SET keepalive")
                            sent = True
                            self.stats["configured"] = True
                            capture_started_utc = _utc_now_iso()
                            capture_end = time.perf_counter() + self.max_duration_s
                    elif raw.startswith(b"SND"):
                        self.stats["frames_received"] += 1
                        iq = parse_kiwi_snd_packet(raw)
                        if iq is None or len(iq) == 0:
                            continue
                        now = time.perf_counter()
                        if first_frame_mono is None:
                            first_frame_mono = now
                            first_iq_utc = _utc_now_iso()
                        last_frame_mono = now
                        last_iq_utc = _utc_now_iso()
                        if fp_bytes < 4096:
                            take = iq[: max(0, 4096 - fp_bytes)].astype("<c8", copy=False).tobytes()
                            fp_hasher.update(take)
                            fp_bytes += len(take)
                        buf = np.concatenate([buf, iq])
                        samples += len(iq)
                        pwr_sum += float(np.sum(np.abs(iq) ** 2))
                        while len(buf) >= self.chunk_samples:
                            block = buf[: self.chunk_samples].copy()
                            buf = buf[self.chunk_samples :]
                            ch = IQChunk(
                                samples=block.astype(np.complex64, copy=False),
                                sample_rate_hz=self.sample_rate_hz,
                                center_freq_hz=self.freq_khz * 1000.0,
                                source_id=self.source_id,
                                chunk_index=chunk_idx,
                                metadata={"transport": "kiwisdr_ws", "host": self.host, "port": self.port,
                                          "capture_start_mono": now - len(block) / self.sample_rate_hz,
                                          "capture_end_mono": now},
                            )
                            chunk_idx += 1
                            self.stats["chunks_emitted"] = chunk_idx
                            q.put(("chunk", ch))
                            if max_chunks is not None and chunk_idx >= max_chunks:
                                stop.set()
                                break
                        if stop.is_set():
                            break
                        if sent and time.perf_counter() >= capture_end:
                            break
        finally:
            self.stats["samples_received"] = int(samples)
            self.stats["iq_received"] = bool(samples > 0)
            if samples > 0:
                self.stats["mean_power_dbfs"] = round(float(10.0 * np.log10(pwr_sum / samples + 1e-12)), 2)
            self.stats["capture_started_utc"] = capture_started_utc or self.stats.get("started_utc")
            self.stats["capture_ended_utc"] = capture_ended_utc or _utc_now_iso()
            self.stats["first_iq_utc"] = first_iq_utc
            self.stats["last_iq_utc"] = last_iq_utc
            self.stats["iq_duration_s"] = round(samples / self.sample_rate_hz, 3) if samples > 0 else 0.0
            if first_frame_mono is not None and last_frame_mono is not None and last_frame_mono > first_frame_mono:
                span = last_frame_mono - first_frame_mono
                self.stats["iq_span_s"] = round(span, 3)
                self.stats["observed_sample_rate_hz"] = round(float(samples) / span, 1)
            self.stats["first_samples_sha256"] = fp_hasher.hexdigest() if fp_bytes > 0 else None
            self.stats["elapsed_s"] = round(time.perf_counter() - t0, 2)


class _RtlSDRChunkSource:
    """Attached RTL-SDR live IQ source (pyrtlsdr).  Raises if hardware/backend is absent."""

    def __init__(self, center_freq_hz: float, sample_rate_hz: float = 2_400_000.0,
                 gain: Optional[float] = None, chunk_samples: int = 65536,
                 max_duration_s: float = 3.0, source_id: str = "rtl_sdr_live") -> None:
        self.center_freq_hz = float(center_freq_hz)
        self.sample_rate_hz = float(sample_rate_hz)
        self.gain = gain
        self.chunk_samples = int(chunk_samples)
        self.max_duration_s = float(max_duration_s)
        self.source_id = str(source_id)
        self.stats: Dict[str, Any] = {"provider": "rtl", "connected": False, "samples_received": 0,
                                      "iq_received": False, "error": None, "started_utc": _utc_now_iso(),
                                      "center_freq_hz": self.center_freq_hz, "sample_rate_hz": self.sample_rate_hz}

    def stream_chunks(self, max_chunks: Optional[int] = None) -> Iterable[IQChunk]:
        try:
            from rtlsdr import RtlSDR  # type: ignore
        except Exception as exc:
            raise RuntimeError("RTL-SDR backend unavailable: Python module 'rtlsdr' (pyrtlsdr) is not installed.") from exc
        sdr = None
        try:
            sdr = RtlSDR()
            sdr.sample_rate = self.sample_rate_hz
            sdr.center_freq = self.center_freq_hz
            if self.gain is not None:
                try:
                    sdr.gain = self.gain
                except Exception:
                    pass
            self.stats["connected"] = True
            t0 = time.perf_counter()
            idx = 0
            while (time.perf_counter() - t0) < self.max_duration_s:
                if max_chunks is not None and idx >= max_chunks:
                    break
                iq = np.asarray(sdr.read_samples(self.chunk_samples), dtype=np.complex64).ravel()
                if len(iq) == 0:
                    break
                now = time.perf_counter()
                self.stats["samples_received"] += int(len(iq))
                self.stats["iq_received"] = True
                yield IQChunk(
                    samples=iq, sample_rate_hz=self.sample_rate_hz,
                    center_freq_hz=self.center_freq_hz, source_id=self.source_id, chunk_index=idx,
                    metadata={"transport": "rtl_sdr", "capture_start_mono": now - len(iq) / self.sample_rate_hz,
                              "capture_end_mono": now},
                )
                idx += 1
        finally:
            if sdr is not None:
                try:
                    sdr.close()
                except Exception:
                    pass


def _query_pnp_sdr_devices(timeout_s: float = 8.0) -> Dict[str, Any]:
    """Best-effort USB/PnP SDR device query (Windows only; honest failure is recorded)."""
    if os.name != "nt":
        return {"queried": False, "devices": [], "error": "not Windows"}
    cmd = (
        "Get-PnpDevice -PresentOnly -ErrorAction SilentlyContinue | "
        "Where-Object { $_.FriendlyName -match 'RTL|SDR|HackRF|Airspy|SDRplay|Pluto|USRP|Funcube' } | "
        "Select-Object -ExpandProperty FriendlyName"
    )
    last_error = None
    for exe in ("powershell", "pwsh"):
        if shutil.which(exe) is None:
            continue
        try:
            proc = subprocess.run([exe, "-NoProfile", "-Command", cmd], capture_output=True, text=True, timeout=timeout_s)
            devices = [ln.strip() for ln in (proc.stdout or "").splitlines() if ln.strip()]
            if devices:
                return {"queried": True, "devices": devices, "error": None}
            last_error = None if proc.returncode == 0 else f"{exe} exit_code={proc.returncode}: {(proc.stderr or '').strip()[:200]}"
            if proc.returncode == 0:
                return {"queried": True, "devices": [], "error": None}
        except Exception as exc:
            last_error = f"{type(exc).__name__}: {exc}"
    return {"queried": True, "devices": [], "error": last_error or "Get-PnpDevice query returned no data"}


def _probe_kiwisdr_host(host: str, port: int = 8073, freq_khz: float = 14074.0,
                        seconds: float = 1.5, use_tls: bool = False,
                        timeout_s: float = 12.0) -> Dict[str, Any]:
    """Connect to one public KiwiSDR, request IQ mode, and report whether real IQ arrived."""
    src = _KiwiSDRChunkSource(host=host, port=port, freq_khz=freq_khz, chunk_samples=4096,
                              max_duration_s=seconds, use_tls=use_tls, timeout_s=timeout_s,
                              source_id="kiwisdr_probe", sample_rate_hz=12000.0)
    chunks: List[IQChunk] = []
    err = None
    try:
        for ch in src.stream_chunks():
            chunks.append(ch)
    except Exception as exc:
        err = f"{type(exc).__name__}: {exc}"
    stats = dict(src.stats)
    stats["chunks_received"] = len(chunks)
    stats["samples_in_chunks"] = int(sum(len(c.samples) for c in chunks))
    if chunks:
        iq = np.concatenate([c.samples for c in chunks])
        stats["chunk_mean_power_dbfs"] = round(float(10.0 * np.log10(float(np.mean(np.abs(iq) ** 2)) + 1e-12)), 2)
    if err and not stats.get("error"):
        stats["error"] = err
    stats["reachable"] = bool(stats.get("connected"))
    stats["iq_received"] = bool(stats.get("iq_received"))
    if stats["iq_received"]:
        stats["message"] = (f"Live KiwiSDR IQ received from {host}:{port} at {freq_khz:g} kHz "
                            f"({stats.get('samples_received')} samples, {stats.get('frames_received')} SND frames).")
    elif stats["reachable"]:
        stats["message"] = f"WebSocket connected to {host}:{port} but no SND IQ frames were decoded within {timeout_s:g}s."
    else:
        stats["message"] = f"KiwiSDR {host}:{port} not reachable: {stats.get('error') or 'connection failed'}"
    return stats


def probe_live_sdr(
    probe_pnp: bool = True,
    probe_kiwisdr: bool = False,
    kiwisdr_hosts: Optional[Sequence[Tuple[str, int, float]]] = None,
    kiwisdr_duration_s: float = 1.5,
) -> Dict[str, Any]:
    """Detect real live-SDR availability: RTL-SDR (module/tool/USB) and optionally a public KiwiSDR."""
    mods = {}
    for name in ("rtlsdr", "pyrtlsdr", "SoapySDR", "uhd", "gnuradio"):
        try:
            import importlib.util

            mods[name] = bool(importlib.util.find_spec(name))
        except Exception:
            mods[name] = False
    tools = {t: shutil.which(t) for t in ("rtl_test", "rtl_sdr", "SoapySDRUtil")}
    usb = _query_pnp_sdr_devices() if probe_pnp else {"queried": False, "devices": [], "error": "PnP query disabled"}
    rtl_available = False
    rtl_device: Optional[Dict[str, Any]] = None
    rtl_error: Optional[str] = None
    if mods.get("rtlsdr"):
        try:
            from rtlsdr import RtlSDR  # type: ignore

            sdr = RtlSDR()
            rtl_device = {
                "tuner_type": str(getattr(sdr, "tuner_type", "unknown")),
                "sample_rate_hz": float(getattr(sdr, "sample_rate", 0.0) or 0.0),
                "center_freq_hz": float(getattr(sdr, "center_freq", 0.0) or 0.0),
            }
            sdr.close()
            rtl_available = True
        except Exception as exc:
            rtl_error = f"{type(exc).__name__}: {exc}"
    else:
        rtl_error = "Python module 'rtlsdr' (pyrtlsdr) is not installed; no RTL-SDR backend available."
    rtl = {
        "available": bool(rtl_available),
        "module_installed": bool(mods.get("rtlsdr")),
        "python_modules": mods,
        "tools": tools,
        "usb_pnp": usb,
        "device": rtl_device,
        "error": rtl_error,
    }
    kiwi: Dict[str, Any] = {"probed": False, "reachable": False, "iq_received": False, "attempts": [], "selected": None}
    if probe_kiwisdr:
        hosts = list(kiwisdr_hosts) if kiwisdr_hosts else list(DEFAULT_KIWISDR_CANDIDATES)
        attempts: List[Dict[str, Any]] = []
        selected: Optional[Dict[str, Any]] = None
        for host, port, freq in hosts:
            info = _probe_kiwisdr_host(host=str(host), port=int(port), freq_khz=float(freq), seconds=kiwisdr_duration_s)
            attempts.append(info)
            if info.get("iq_received"):
                selected = info
                break
        kiwi = {
            "probed": True,
            "reachable": any(bool(a.get("reachable")) for a in attempts),
            "iq_received": selected is not None,
            "attempts": attempts,
            "selected": selected,
            "note": ("Public KiwiSDR candidate hosts discovered from the receiverbook.de public listing during R1 work; "
                     "probe attempts are real WebSocket connections. A successful probe is genuine live RF reception "
                     "capability evidence, not part of the 3 recorded-OTA transmissions."),
        }
        if selected is not None:
            kiwi["host"] = selected.get("host")
            kiwi["port"] = selected.get("port")
            kiwi["freq_khz"] = selected.get("freq_khz")
            kiwi["samples_received"] = selected.get("samples_received")
            kiwi["mean_power_dbfs"] = selected.get("mean_power_dbfs")
            kiwi["message"] = selected.get("message")
            kiwi["live_source_spec_hint"] = {
                "provider": "kiwisdr", "kiwi_host": selected.get("host"), "kiwi_port": selected.get("port"),
                "kiwi_freq_khz": selected.get("freq_khz"), "kiwi_use_tls": selected.get("scheme") == "wss",
            }
        else:
            kiwi["message"] = "; ".join(str(a.get("message")) for a in attempts) or "No KiwiSDR host reachable."
    return {
        "probed_at_utc": _utc_now_iso(),
        "rtl_sdr": rtl,
        "kiwisdr": kiwi,
        "attached_usb_sdr": bool(usb.get("devices") or rtl_available),
        "any_live_sdr_available": bool(rtl_available or kiwi.get("iq_received")),
        "any_live_sdr_available": bool(rtl_available or kiwi.get("iq_received")),
        "official_live_reception_demonstrated": False,
        "recorded_ota_replay_is_live_rf": False,
        "note": ("LIVE SDR means real live RF.  Recorded OTA replay is NOT live RF.  "
                 "official_live_reception_demonstrated remains false for the 3-transmission A/B/C demo because "
                 "those three are recorded OTA replay."),
    }


# ---------------------------------------------------------------------------
# R1 Engine
# ---------------------------------------------------------------------------

class R1StreamingTriageEngine:
    """Streaming burst-detection + queue + rapid-triage engine for R1.

    Reuses phase2 StreamingBurstDetector, IQRingBuffer, BoundedBurstQueue, RapidTriageEngine
    (and through it SignalInvestigationEngine, ASTRAFusionEngine, SymbolRateEstimator),
    and additionally calls ASTRAFusionEngine.predict_1d_only / predict_2d_only directly for
    individual branch evidence.
    """

    def __init__(self, device: str = "cpu", top_k: int = 3, root: Optional[Any] = None) -> None:
        self.device = str(device)
        self.top_k = int(top_k)
        self.root = Path(root) if root is not None else ROOT
        self._triage: Optional[RapidTriageEngine] = None
        self._fusion: Any = None
        self._sr: Any = None
        self._rf: Any = None
        self._warmup_info: Optional[Dict[str, Any]] = None
        self._instrumented = False
        self._ctx_holder: Dict[str, Any] = {"ctx": None}
        self._run_lock = threading.RLock()

    # -- model lifecycle ---------------------------------------------------
    def warmup(self) -> Dict[str, Any]:
        """Pre-loads the real models once so per-burst latency excludes cold-start model loading."""
        with self._run_lock:
            if self._triage is not None and self._warmup_info is not None:
                return dict(self._warmup_info)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*Trying to unpickle estimator.*")
                t0 = _stamp()
                triage = RapidTriageEngine(device=self.device, top_k=self.top_k)
                triage.warmup()
                t1 = _stamp()
            self._triage = triage
            self._fusion = triage._get_fusion()
            self._sr = triage._get_sr()
            self._rf = triage._get_rf()
            rf_njobs_set = _force_rf_single_thread(self._rf)
            self._warmup_info = {
                "warmup_ms": _ms(t1[0], t0[0]),
                "warmup_started_utc": t0[1],
                "warmup_finished_utc": t1[1],
                "device": self.device,
                "models_loaded": {
                    "fusion_1d": bool(getattr(self._fusion, "adapter_1d", None) is not None),
                    "fusion_2d": bool(getattr(self._fusion, "adapter_2d", None) is not None),
                    "symbol_rate_xgboost_fitted": bool(getattr(getattr(self._sr, "ranker", None), "is_fitted", False)),
                    "rf_family_quality": self._rf is not None,
                },
                "rf_single_thread_forced_estimators": rf_njobs_set,
                "rf_note": ("RandomForest n_jobs forced to 1 in the R1 engine so family/quality inference runs reliably "
                            "(avoids joblib thread-pool pipe creation failing under the sandbox) and stays fast on CPU."),
                "note": "Models are pre-loaded before streaming so burst latency is warm inference latency.",
            }
            return dict(self._warmup_info)

    def _ensure_instrumented(self) -> None:
        """Instrument the existing triage components with passive timing/capture wrappers."""
        if self._instrumented:
            return
        self.warmup()
        triage = self._triage
        assert triage is not None
        holder = self._ctx_holder

        real_inv = triage.investigator
        orig_investigate = real_inv.investigate
        orig_update = real_inv.update_with_hypotheses

        def _investigate(*args: Any, **kwargs: Any) -> Any:
            ctx = holder.get("ctx")
            res = orig_investigate(*args, **kwargs)
            if ctx is not None:
                mono, utc = _stamp()
                ctx["dsp_done_mono"] = mono
                ctx["dsp_done_utc"] = utc
            return res

        def _update(profile: Any, *args: Any, **kwargs: Any) -> Any:
            ctx = holder.get("ctx")
            res = orig_update(profile, *args, **kwargs)
            if ctx is not None:
                mono, utc = _stamp()
                ctx["ml_done_mono"] = mono
                ctx["ml_done_utc"] = utc
            return res

        triage.investigator = SimpleNamespace(investigate=_investigate, update_with_hypotheses=_update)

        fusion = self._fusion
        orig_predict = fusion.predict

        def _timed_predict(iq_window: Any, *args: Any, **kwargs: Any) -> Any:
            ctx = holder.get("ctx")
            t0 = time.perf_counter()
            res = orig_predict(iq_window, *args, **kwargs)
            dt = (time.perf_counter() - t0) * 1000.0
            if ctx is not None:
                ctx.setdefault("fusion_durations_ms", []).append(round(dt, 3))
                try:
                    wlen = int(len(iq_window))
                except Exception:
                    wlen = 2048
                ctx.setdefault("fusion_windows", []).append({
                    "window_index": len(ctx.get("fusion_windows", [])),
                    "window_length_samples": wlen,
                    "fusion": _fusion_summary(res),
                    # Top-level convenience copies (backward-compatible schema).
                    "predicted_class": str(getattr(res, "predicted_class", "UNKNOWN")),
                    "confidence": round(float(getattr(res, "confidence", 0.0)), 6),
                    "top_k": _topk_clean(getattr(res, "top_k", []), 5),
                    "probabilities": {str(k): round(float(v), 6) for k, v in (getattr(res, "probabilities", {}) or {}).items()},
                })
            return res

        fusion.predict = _timed_predict

        rf = self._rf
        orig_pf = rf.predict_family
        orig_pq = rf.predict_quality

        def _timed_pf(*args: Any, **kwargs: Any) -> Any:
            ctx = holder.get("ctx")
            t0 = time.perf_counter()
            res = orig_pf(*args, **kwargs)
            if ctx is not None:
                ctx.setdefault("rf_durations_ms", []).append(round((time.perf_counter() - t0) * 1000.0, 3))
                ctx["rf_family"] = res
            return res

        def _timed_pq(*args: Any, **kwargs: Any) -> Any:
            ctx = holder.get("ctx")
            t0 = time.perf_counter()
            res = orig_pq(*args, **kwargs)
            if ctx is not None:
                ctx.setdefault("rf_durations_ms", []).append(round((time.perf_counter() - t0) * 1000.0, 3))
                ctx["rf_quality"] = res
            return res

        rf.predict_family = _timed_pf
        rf.predict_quality = _timed_pq

        sr = self._sr
        orig_estimate = sr.estimate

        def _timed_estimate(*args: Any, **kwargs: Any) -> Any:
            ctx = holder.get("ctx")
            t0 = time.perf_counter()
            res = orig_estimate(*args, **kwargs)
            dt = round((time.perf_counter() - t0) * 1000.0, 3)
            if ctx is not None:
                ctx["symbol_rate_ms"] = dt
                ctx["symbol_rate"] = res
            return res

        sr.estimate = _timed_estimate
        self._instrumented = True

    # -- per-burst analysis ------------------------------------------------
    def _analyze_burst(self, burst: DetectedBurst, row: Dict[str, Any]) -> Dict[str, Any]:
        """Run real triage + direct 1D/2D branch evidence on one detected burst."""
        if self._triage is None:
            self.warmup()
        self._ensure_instrumented()
        triage = self._triage
        fusion = self._fusion
        sr = self._sr
        assert triage is not None and fusion is not None and sr is not None

        ctx: Dict[str, Any] = {"fusion_durations_ms": [], "fusion_windows": [], "rf_durations_ms": []}
        self._ctx_holder["ctx"] = ctx
        a_mono, a_utc = _stamp()
        result = None
        error: Optional[str] = None
        try:
            result = triage.triage_burst(burst)
        except Exception as exc:  # pragma: no cover - defensive
            error = f"{type(exc).__name__}: {exc}"
        tr_mono, tr_utc = _stamp()
        self._ctx_holder["ctx"] = None
        if result is None:
            raise RuntimeError(error or "RapidTriageEngine.triage_burst failed")

        iq = np.asarray(burst.samples, dtype=np.complex64)
        profile = result.profile
        nrm = _normalized_burst(iq, profile)
        n_norm = int(len(nrm))
        if n_norm >= 4096:
            triage_win_starts = [0, max(0, (n_norm - 2048) // 2), max(0, n_norm - 2048)]
        else:
            triage_win_starts = [0]

        captured_fusion = list(ctx.get("fusion_windows") or [])
        if not captured_fusion:
            fp = fusion.predict(nrm[:2048], source_signal_id=burst.burst_id)
            captured_fusion = [{
                "window_index": 0, "window_length_samples": int(min(2048, n_norm)),
                "fusion": _fusion_summary(fp),
                "predicted_class": str(getattr(fp, "predicted_class", "UNKNOWN")),
                "confidence": round(float(getattr(fp, "confidence", 0.0)), 6),
                "top_k": _topk_clean(getattr(fp, "top_k", []), 5),
                "probabilities": {str(k): round(float(v), 6) for k, v in (getattr(fp, "probabilities", {}) or {}).items()},
            }]
        if len(captured_fusion) == len(triage_win_starts):
            window_starts = list(triage_win_starts)
        else:
            window_starts = [0] * len(captured_fusion)

        # Direct branch inference on the SAME windows the triage engine used (multi-window).
        win_records: List[Dict[str, Any]] = []
        p1_list: List[Any] = []
        p2_list: List[Any] = []
        e1_total_ms = 0.0
        e2_total_ms = 0.0
        for wi, ws in enumerate(window_starts):
            seg = nrm[ws : ws + 2048]
            if len(seg) < 2048:
                seg = np.pad(seg, (0, 2048 - len(seg)))
            seg = seg.astype(np.complex64, copy=False)
            t0 = time.perf_counter()
            p1 = fusion.predict_1d_only(seg, source_signal_id=burst.burst_id, window_start=int(ws), window_end=int(ws + len(seg)))
            t1 = time.perf_counter()
            p2 = fusion.predict_2d_only(seg, source_signal_id=burst.burst_id, window_start=int(ws), window_end=int(ws + len(seg)))
            t2 = time.perf_counter()
            e1_total_ms += (t1 - t0) * 1000.0
            e2_total_ms += (t2 - t1) * 1000.0
            p1_list.append(p1)
            p2_list.append(p2)
            fw = captured_fusion[wi] if wi < len(captured_fusion) else {}
            fw["window_index"] = wi
            fw["window_start_sample"] = int(ws)
            fw["window_length_samples"] = int(len(seg))
            win_records.append({
                "window_index": wi,
                "window_start_sample": int(ws),
                "window_length_samples": int(len(seg)),
                "resnet_1d": _branch_summary(p1, "ASTRAFusionEngine.predict_1d_only", wi, int(len(seg)), window_start=int(ws)),
                "spectrogram_2d": _branch_summary(p2, "ASTRAFusionEngine.predict_2d_only", wi, int(len(seg)), window_start=int(ws)),
                "fusion": fw.get("fusion"),
            })
        ev_mono, ev_utc = _stamp()

        def _agg_branch(preds: Sequence[Any], source: str) -> Dict[str, Any]:
            probs_list = [_prob_dict_from_branch(p) for p in preds]
            agg = _mean_prob_dicts(probs_list)
            top = sorted(agg.items(), key=lambda kv: kv[1], reverse=True)[:5]
            first = preds[0] if preds else None
            return {
                "model_name": str(getattr(first, "model_name", "")),
                "model_version": str(getattr(first, "model_version", "")),
                "predicted_class": str(top[0][0]) if top else "UNKNOWN",
                "confidence": round(float(top[0][1]), 6) if top else 0.0,
                "top_k": [{"rank": i + 1, "class": str(c), "probability": round(float(p), 6)} for i, (c, p) in enumerate(top)],
                "aggregation": f"mean class probabilities over {len(preds)} triage window(s)",
                "window_count": int(len(preds)),
                "source": source,
                "windows": [
                    {"window_index": i, "window_start_sample": int(window_starts[i]),
                     "predicted_class": str(getattr(p, "predicted_class", "UNKNOWN")),
                     "confidence": round(float(getattr(p, "confidence", 0.0)), 6),
                     "top_k": _topk_clean(getattr(p, "top_k", []), 3)}
                    for i, p in enumerate(preds)
                ],
            }

        def _agg_fusion(windows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
            probs_list = [w.get("probabilities") or {} for w in windows]
            probs_list = [p for p in probs_list if p]
            agg = _mean_prob_dicts(probs_list)
            top = sorted(agg.items(), key=lambda kv: kv[1], reverse=True)[:5]
            base = dict(windows[0].get("fusion") or {}) if windows else {}
            if top:
                base["predicted_class"] = str(top[0][0])
                base["confidence"] = round(float(top[0][1]), 6)
                base["top_k"] = [{"rank": i + 1, "class": str(c), "probability": round(float(p), 6)} for i, (c, p) in enumerate(top)]
            base["aggregation"] = (f"mean raw fusion probabilities over {len(probs_list)} triage window(s); the triage card applies "
                                   "the same multi-window averaging plus an RF-family boost")
            base["window_count"] = int(len(probs_list))
            return base

        resnet_1d = _agg_branch(p1_list, "ASTRAFusionEngine.predict_1d_only")
        spectrogram_2d = _agg_branch(p2_list, "ASTRAFusionEngine.predict_2d_only")
        fusion_agg = _agg_fusion(captured_fusion)

        sr_res = ctx.get("symbol_rate")
        sr_fallback = False
        if sr_res is None:
            sr_fallback = True
            sr_t0 = time.perf_counter()
            sr_res = sr.estimate(nrm[: min(len(nrm), 16384)], sample_rate_hz=float(burst.sample_rate_hz))
            ctx["symbol_rate_ms"] = round((time.perf_counter() - sr_t0) * 1000.0, 3)

        rf_ctx = ctx.get("rf_family") if isinstance(ctx.get("rf_family"), dict) else {}
        rf_family_summary = {
            "predicted_family": str(rf_ctx.get("predicted_family", getattr(profile, "rf_family", "UNKNOWN"))),
            "confidence": round(float(rf_ctx.get("confidence", getattr(profile, "rf_confidence", 0.0))), 4),
            "status": rf_ctx.get("status"),
            "probabilities": dict(rf_ctx.get("probabilities", {}) or {}),
            "source": "RandomForestSupportEngine.predict_family (real inference; n_jobs=1)",
        }
        model_evidence = {
            "resnet_1d": resnet_1d,
            "spectrogram_2d": spectrogram_2d,
            "fusion": fusion_agg,
            "fusion_windows": captured_fusion,
            "windows": win_records,
            "symbol_rate_xgboost": {
                "best_symbol_rate_hz": round(float(getattr(sr_res, "best_symbol_rate_hz", 0.0)), 3),
                "samples_per_symbol": round(float(getattr(sr_res, "samples_per_symbol", 0.0)), 4),
                "confidence": round(float(getattr(sr_res, "confidence", 0.0)), 4),
                "status": str(getattr(sr_res, "status", "UNKNOWN")),
                "confidence_margin": round(float(getattr(sr_res, "confidence_margin", 0.0)), 4),
                "top_k": _symbol_rate_candidates(sr_res, 5),
                "model_version": str(getattr(sr_res, "model_version", "")),
                "xgboost_model_loaded": bool(getattr(getattr(sr, "ranker", None), "is_fitted", False)),
                "evidence_source": "SymbolRateEstimator.estimate (XGBoost candidate ranker over DSP evidence; real inference)",
                "unknown_reason": getattr(sr_res, "unknown_reason", None),
                "dsp_evidence": getattr(sr_res, "dsp_evidence", {}),
            },
            "rf_family": rf_family_summary,
            "triage_card_modulation": {
                "predicted_class": str(getattr(result, "estimated_modulation", "UNKNOWN")),
                "confidence": round(float(getattr(result, "confidence", 0.0)), 6),
                "top_k": list(getattr(result, "top_k_modulations", []) or []),
                "note": ("RapidTriageEngine card value = averaged top-k fusion across triage windows + optional RF-family boost; "
                         "this is the value shown on the triage card. Branch rows above are direct per-window mean-probability aggregates."),
            },
            "window_note": ("resnet_1d / spectrogram_2d were produced by direct ASTRAFusionEngine.predict_1d_only / predict_2d_only calls on "
                            "every triage window (same windows RapidTriageEngine uses); fusion = mean of the raw ASTRAFusionEngine.predict "
                            "probabilities captured from the triage call across those windows. Predictions are real model inference on the "
                            "detected burst; no dataset metadata or ground-truth labels were used."),
        }
        stamps = {
            "analysis_start_mono": a_mono, "analysis_start_utc": a_utc,
            "dsp_done_mono": ctx.get("dsp_done_mono"), "dsp_done_utc": ctx.get("dsp_done_utc"),
            "ml_done_mono": ctx.get("ml_done_mono"), "ml_done_utc": ctx.get("ml_done_utc"),
            "triage_ready_mono": tr_mono, "triage_ready_utc": tr_utc,
            "evidence_ready_mono": ev_mono, "evidence_ready_utc": ev_utc,
            "rf_latency_ms": round(float(sum(ctx.get("rf_durations_ms") or [])), 3) if ctx.get("rf_durations_ms") else None,
            "fusion_latency_ms": round(float(sum(ctx.get("fusion_durations_ms") or [])), 3) if ctx.get("fusion_durations_ms") else None,
            "symbol_rate_latency_ms": ctx.get("symbol_rate_ms"),
            "evidence_1d_ms": round(float(e1_total_ms), 3),
            "evidence_2d_ms": round(float(e2_total_ms), 3),
            "evidence_latency_ms": round((ev_mono - tr_mono) * 1000.0, 3),
            "symbol_rate_fallback_used": sr_fallback,
            "triage_model_calls": {
                "fusion_windows": len(captured_fusion),
                "triage_window_offsets": window_starts,
                "rf_calls": len(ctx.get("rf_durations_ms") or []),
                "symbol_rate_calls": 1,
                "direct_1d_calls": len(p1_list),
                "direct_2d_calls": len(p2_list),
            },
        }
        return {
            "triage": result.to_dict(),
            "model_evidence": model_evidence,
            "stamps": stamps,
        }

    # -- row helpers -------------------------------------------------------
    @staticmethod
    def _public_queue_row(row: Dict[str, Any], t0_mono: Optional[float]) -> Dict[str, Any]:
        def rel(mono: Optional[float]) -> Optional[float]:
            if mono is None or t0_mono is None:
                return None
            return round(float(mono) - float(t0_mono), 4)

        return {
            "burst_id": row.get("burst_id"),
            "capture_id": row.get("capture_id"),
            "source_id": row.get("source_id"),
            "burst_index": row.get("burst_index"),
            "start_sample": row.get("start_sample"),
            "end_sample": row.get("end_sample"),
            "start_ms": row.get("start_ms"),
            "end_ms": row.get("end_ms"),
            "duration_ms": row.get("duration_ms"),
            "sample_count": row.get("sample_count"),
            "emission": row.get("emission"),
            "estimated_snr_db": row.get("estimated_snr_db"),
            "detected_utc": row.get("detected_utc"),
            "queue_entry_utc": row.get("queue_entry_utc"),
            "queue_entry_monotonic_s": rel(row.get("queue_entry_mono")),
            "status": row.get("status"),
            "status_history": [dict(h) for h in row.get("status_history", [])],
            "latency_ms": row.get("end_to_end_latency_ms"),
            "end_to_end_latency_ms": row.get("end_to_end_latency_ms"),
            "triage_compute_ms": row.get("triage_compute_ms"),
            "queue_wait_ms": row.get("queue_wait_ms"),
            "within_10s_sla": row.get("within_10s_sla"),
            "triage_ready_utc": row.get("triage_ready_utc"),
            "error": row.get("error"),
        }

    def _finalize_success(self, row: Dict[str, Any], analysis: Dict[str, Any],
                          t0_mono: Optional[float]) -> Dict[str, Any]:
        stamps = analysis["stamps"]
        triage = analysis["triage"]
        rel = (lambda m: None if (m is None or t0_mono is None) else round(float(m) - float(t0_mono), 4))
        arr = row.get("burst_arrival_mono")
        cap = row.get("capture_completion_mono")
        det = row.get("detection_mono")
        qe = row.get("queue_entry_mono")
        an = stamps.get("analysis_start_mono")
        dsp = stamps.get("dsp_done_mono")
        ml = stamps.get("ml_done_mono")
        tr = stamps.get("triage_ready_mono")
        ev = stamps.get("evidence_ready_mono")

        timing = {
            "burst_arrival_utc": row.get("burst_arrival_utc"),
            "capture_completion_utc": row.get("capture_completion_utc"),
            "detection_utc": row.get("detected_utc"),
            "queue_entry_utc": row.get("queue_entry_utc"),
            "analysis_start_utc": stamps.get("analysis_start_utc"),
            "dsp_completion_utc": stamps.get("dsp_done_utc"),
            "ml_completion_utc": stamps.get("ml_done_utc"),
            "triage_ready_utc": stamps.get("triage_ready_utc"),
            "evidence_ready_utc": stamps.get("evidence_ready_utc"),
            "burst_start_sample": row.get("start_sample"),
            "burst_end_sample": row.get("end_sample"),
            "emission": row.get("emission"),
            "burst_arrival_monotonic_s": rel(arr),
            "capture_completion_monotonic_s": rel(cap),
            "detection_monotonic_s": rel(det),
            "queue_entry_monotonic_s": rel(qe),
            "analysis_start_monotonic_s": rel(an),
            "dsp_completion_monotonic_s": rel(dsp),
            "ml_completion_monotonic_s": rel(ml),
            "triage_ready_monotonic_s": rel(tr),
            "evidence_ready_monotonic_s": rel(ev),
            "detection_latency_ms": _ms(det, cap),
            "queue_wait_ms": _ms(an, qe),
            "dsp_latency_ms": _ms(dsp, an),
            "model_latency_ms": _ms(ml, dsp),
            "rf_latency_ms": stamps.get("rf_latency_ms"),
            "fusion_latency_ms": stamps.get("fusion_latency_ms"),
            "symbol_rate_latency_ms": stamps.get("symbol_rate_latency_ms"),
            "card_assembly_ms": _ms(tr, ml),
            "triage_compute_ms": _ms(tr, an),
            "evidence_1d_ms": stamps.get("evidence_1d_ms"),
            "evidence_2d_ms": stamps.get("evidence_2d_ms"),
            "evidence_latency_ms": stamps.get("evidence_latency_ms"),
            "capture_completion_to_triage_ms": _ms(tr, cap),
            "capture_completion_to_evidence_ms": _ms(ev, cap),
            "arrival_to_triage_ms": _ms(tr, arr),
            "arrival_to_evidence_ms": _ms(ev, arr),
            "full_burst_processing_ms": _ms(ev, an),
            "symbol_rate_fallback_used": bool(stamps.get("symbol_rate_fallback_used")),
            "triage_model_calls": stamps.get("triage_model_calls"),
        }
        c2t = timing["capture_completion_to_triage_ms"]
        c2e = timing["capture_completion_to_evidence_ms"]
        within = bool(c2t is not None and c2e is not None and c2t <= 10_000.0 and c2e <= 10_000.0)
        timing["within_10s_sla"] = within
        timing["latency_reference"] = (
            "detection = burst-end chunk received -> detector emitted; queue_wait = queue entry -> analysis start; "
            "dsp = analysis start -> investigator.investigate returned; model = DSP done -> hypotheses updated "
            "(RF + fusion + symbol-rate); capture_completion_to_triage = burst last sample captured -> triage card "
            "available; arrival_to_triage = burst first sample captured -> triage card available; "
            "within_10s_sla uses capture_completion_to_triage AND capture_completion_to_evidence (queue-inclusive)."
        )

        triage_card = {
            "burst_id": row.get("burst_id"),
            "source_id": row.get("source_id"),
            "capture_id": row.get("capture_id"),
            "burst_index": row.get("burst_index"),
            "estimated_modulation": triage.get("estimated_modulation"),
            "confidence": triage.get("confidence"),
            "estimated_symbol_rate_hz": triage.get("estimated_symbol_rate_hz"),
            "estimated_cfo_hz": triage.get("estimated_cfo_hz"),
            "estimated_snr_db": triage.get("estimated_snr_db"),
            "bandwidth_hz": triage.get("bandwidth_hz"),
            "duration_ms": triage.get("duration_ms"),
            "sample_count": triage.get("sample_count"),
            "triage_latency_ms": triage.get("triage_latency_ms"),
            "triage_compute_ms": timing["triage_compute_ms"],
            "queue_wait_ms": timing["queue_wait_ms"],
            "end_to_end_latency_ms": timing["capture_completion_to_triage_ms"],
            "within_10s_sla": within,
            "within_10s_sla_compute_only": triage.get("within_10s_sla"),
            "status": triage.get("status"),
            "timestamp_utc": triage.get("timestamp_utc"),
            "emission": row.get("emission"),
            "is_ood_unknown": triage.get("is_ood_unknown"),
        }

        row["triage_ready_utc"] = timing["triage_ready_utc"]
        row["evidence_ready_utc"] = timing["evidence_ready_utc"]
        row["end_to_end_latency_ms"] = timing["capture_completion_to_triage_ms"]
        row["capture_completion_to_evidence_ms"] = timing["capture_completion_to_evidence_ms"]
        row["queue_wait_ms"] = timing["queue_wait_ms"]
        row["triage_compute_ms"] = timing["triage_compute_ms"]
        row["within_10s_sla"] = within
        row["status"] = "TRIAGE_READY"
        row["status_history"].append({"status": "TRIAGE_READY", "timestamp_utc": timing["triage_ready_utc"]})

        qrow = self._public_queue_row(row, t0_mono)
        return {
            "burst_id": row.get("burst_id"),
            "source_id": row.get("source_id"),
            "capture_id": row.get("capture_id"),
            "burst_index": row.get("burst_index"),
            "status": "TRIAGE_READY",
            "emission": row.get("emission"),
            "timing": timing,
            "triage": triage,
            "triage_card": triage_card,
            "model_evidence": analysis["model_evidence"],
            "queue": qrow,
        }

    def _finalize_failure(self, row: Dict[str, Any], error: str, t0_mono: Optional[float]) -> Dict[str, Any]:
        qrow = self._public_queue_row(row, t0_mono)
        stamps = row.get("_failure_stamps") or {}
        timing = {
            "burst_arrival_utc": row.get("burst_arrival_utc"),
            "capture_completion_utc": row.get("capture_completion_utc"),
            "detection_utc": row.get("detected_utc"),
            "queue_entry_utc": row.get("queue_entry_utc"),
            "analysis_start_utc": stamps.get("analysis_start_utc"),
            "triage_ready_utc": stamps.get("triage_ready_utc"),
            "queue_wait_ms": _ms(stamps.get("analysis_start_mono"), row.get("queue_entry_mono")),
            "within_10s_sla": None,
            "error": error,
        }
        return {
            "burst_id": row.get("burst_id"),
            "source_id": row.get("source_id"),
            "capture_id": row.get("capture_id"),
            "burst_index": row.get("burst_index"),
            "status": row.get("status", "ERROR"),
            "emission": row.get("emission"),
            "timing": timing,
            "triage": None,
            "triage_card": None,
            "model_evidence": {"error": error},
            "queue": qrow,
        }

    # -- producer / consumer ----------------------------------------------
    def _producer(
        self,
        spec: SourceSpec,
        classification: str,
        fs: float,
        cf: Optional[float],
        chunk_iter_factory: Callable[[], Iterable[IQChunk]],
        state: Dict[str, Any],
        progress_callback: Optional[Callable[[Dict[str, Any]], None]],
    ) -> None:
        t0_epoch = time.time()
        t0_mono, t0_utc = _stamp()
        state["t0_epoch"] = t0_epoch
        state["t0_mono"] = t0_mono
        state["t0_utc"] = t0_utc
        chunk_log: List[Dict[str, Any]] = state["chunk_log"]
        rows: List[Dict[str, Any]] = state["rows"]
        rows_by_id: Dict[str, Dict[str, Any]] = state["rows_by_id"]
        detector: StreamingBurstDetector = state["detector"]
        ring: IQRingBuffer = state["ring"]
        burst_q: BoundedBurstQueue = state["burst_q"]
        power: _PowerAccumulator = state["power"]
        max_bursts = int(spec.max_bursts)
        sample_limit = int(spec.max_duration_s * fs) if spec.max_duration_s else None
        processed = 0
        chunk_idx = 0
        stopped = None
        burst_index = 0
        first_chunk_utc = None
        last_chunk_utc = None

        def register(burst: DetectedBurst, emission: str, det_mono: float, det_utc: str) -> None:
            nonlocal burst_index
            cap_arr, cap_comp = _burst_capture_times(burst, chunk_log, fs)
            q_entry_mono, q_entry_utc = _stamp()
            idx = len(rows)
            row: Dict[str, Any] = {
                "burst_id": burst.burst_id,
                "capture_id": burst.source_id,
                "source_id": burst.source_id,
                "burst_index": idx,
                "start_sample": int(burst.start_sample),
                "end_sample": int(burst.end_sample),
                "start_ms": round(int(burst.start_sample) / fs * 1000.0, 2),
                "end_ms": round(int(burst.end_sample) / fs * 1000.0, 2),
                "duration_ms": round(len(burst.samples) / fs * 1000.0, 2),
                "sample_count": int(len(burst.samples)),
                "emission": emission,
                "estimated_snr_db": float(burst.estimated_snr_db),
                "sample_rate_hz": float(fs),
                "center_freq_hz": cf,
                "burst_arrival_mono": cap_arr,
                "burst_arrival_utc": None,
                "capture_completion_mono": cap_comp,
                "capture_completion_utc": None,
                "detection_mono": det_mono,
                "detected_utc": det_utc,
                "queue_entry_mono": q_entry_mono,
                "queue_entry_utc": q_entry_utc,
                "status": "QUEUED",
                "status_history": [
                    {"status": "DETECTED", "timestamp_utc": det_utc},
                    {"status": "QUEUED", "timestamp_utc": q_entry_utc},
                ],
                "error": None,
            }
            # ISO UTC timestamps for capture-interval boundaries (derived from the UTC clock at t0).
            try:
                t0_epoch = state.get("t0_epoch", time.time())
                row["burst_arrival_utc"] = datetime.fromtimestamp(t0_epoch + (cap_arr - t0_mono), tz=timezone.utc).isoformat()
                row["capture_completion_utc"] = datetime.fromtimestamp(t0_epoch + (cap_comp - t0_mono), tz=timezone.utc).isoformat()
            except Exception:
                row["burst_arrival_utc"] = det_utc
                row["capture_completion_utc"] = det_utc
            ok = burst_q.put_nowait(burst)
            if ok:
                rows.append(row)
                rows_by_id[burst.burst_id] = row
                state["bursts_enqueued"] = state.get("bursts_enqueued", 0) + 1
                burst_index += 1
                state["queue_depth_observed"] = max(int(state.get("queue_depth_observed", 0)), int(burst_q.qsize()))
                state["burst_buffers"][burst.burst_id] = burst
                _emit(progress_callback, {"event": "burst_detected", "source_id": spec.source_id,
                                          "burst_id": burst.burst_id, "burst_index": idx,
                                          "start_ms": row["start_ms"], "end_ms": row["end_ms"],
                                          "emission": emission, "estimated_snr_db": row["estimated_snr_db"]})
            else:
                row["status"] = "DROPPED"
                row["status_history"] = [
                    {"status": "DETECTED", "timestamp_utc": det_utc},
                    {"status": "DROPPED", "timestamp_utc": q_entry_utc, "detail": "bounded queue full"},
                ]
                row["error"] = "Dropped: bounded burst queue full"
                rows.append(row)
                rows_by_id[burst.burst_id] = row
                state["queue_dropped"] = int(state.get("queue_dropped", 0)) + 1
                _emit(progress_callback, {"event": "burst_dropped", "source_id": spec.source_id,
                                          "burst_id": burst.burst_id})

        try:
            chunk_iter = chunk_iter_factory()
            for chunk in chunk_iter:
                if state.get("stop_requested"):
                    stopped = "stop_requested"
                    break
                arr = np.asarray(chunk.samples, dtype=np.complex64).ravel()
                if len(arr) == 0:
                    continue
                if sample_limit is not None:
                    remaining = sample_limit - processed
                    if remaining <= 0:
                        stopped = "max_duration_reached"
                        break
                    if len(arr) > remaining:
                        arr = arr[:remaining]
                c_idx = chunk_idx
                if not state.get("fs"):
                    state["fs"] = float(chunk.sample_rate_hz)
                live_meta = dict(chunk.metadata or {})
                # Pacing: recorded OTA replay is paced so every chunk becomes available at its captured end time.
                if spec.pace_realtime and spec.kind != "live_sdr":
                    target_end = t0_mono + (processed + len(arr)) / fs
                    wait = target_end - time.perf_counter()
                    if wait > 0:
                        time.sleep(wait)
                proc_start = time.perf_counter()
                proc_start_utc = _utc_now_iso()
                if first_chunk_utc is None:
                    first_chunk_utc = proc_start_utc
                # capture interval for this chunk
                if spec.kind == "live_sdr" and live_meta.get("capture_end_mono") is not None:
                    cap_start = float(live_meta.get("capture_start_mono", proc_start - len(arr) / fs))
                    cap_end = float(live_meta.get("capture_end_mono", proc_start))
                elif spec.pace_realtime and spec.kind != "live_sdr":
                    cap_start = t0_mono + processed / fs
                    cap_end = t0_mono + (processed + len(arr)) / fs
                else:
                    cap_start = proc_start
                    cap_end = proc_start + len(arr) / fs
                entry = {
                    "chunk_index": c_idx,
                    "start_sample": int(processed),
                    "end_sample": int(processed + len(arr)),
                    "capture_start_mono": cap_start,
                    "capture_end_mono": cap_end,
                    "process_start_mono": proc_start,
                    "process_end_mono": proc_start,
                }
                chunk_log.append(entry)
                ring.write(arr)
                power.add(arr)
                # Keep a bounded sample preview for live feeds (file previews come from the file probe).
                if spec.kind == "live_sdr":
                    if state.get("preview_samples", 0) < 400_000:
                        state["preview_parts"].append(arr.copy())
                        state["preview_samples"] = state.get("preview_samples", 0) + len(arr)
                chunk.samples = arr
                chunk.metadata = {**live_meta, "transport": live_meta.get("transport", "declared_ota")}
                bursts = detector.feed(chunk)
                proc_end = time.perf_counter()
                entry["process_end_mono"] = proc_end
                processed += len(arr)
                chunk_idx += 1
                last_chunk_utc = _utc_now_iso()
                # Track the detector's time-varying running noise floor (the scalar end-of-stream floor
                # alone is misleading when the floor adapts to a long continuous signal, e.g. POCSAG).
                _floor = getattr(detector, "_noise_floor_pwr", None)
                if _floor is not None and np.isfinite(_floor) and _floor > 0:
                    _floor_db = float(10.0 * np.log10(max(float(_floor), 1e-15)))
                    state.setdefault("floor_series", []).append({
                        "t_ms": round(processed / fs * 1000.0, 2),
                        "noise_floor_dbfs": round(_floor_db, 2),
                        "threshold_dbfs": round(_floor_db + float(spec.threshold_db), 2),
                    })
                state["chunks_processed"] = chunk_idx
                state["samples_processed"] = processed
                for b in bursts:
                    det_mono, det_utc = _stamp()
                    emission = "max_burst_length" if len(b.samples) >= int(spec.max_burst_samples) else "hangover_close"
                    register(b, emission, det_mono, det_utc)
                    if state.get("bursts_enqueued", 0) >= max_bursts:
                        stopped = "max_bursts_reached"
                        break
                if stopped == "max_bursts_reached":
                    break
                if chunk_idx % 8 == 0:
                    _emit(progress_callback, {
                        "event": "chunk", "source_id": spec.source_id,
                        "chunks_processed": chunk_idx, "samples_processed": processed,
                        "capture_fraction": round(processed / max(1, int(sample_limit or state.get("input_samples") or processed)), 4),
                    })
                if state.get("stop_requested"):
                    stopped = "stop_requested"
                    break
                if sample_limit is not None and processed >= sample_limit:
                    stopped = "max_duration_reached"
                    break
            # End of stream (or early stop): flush any in-progress burst / continuous fallback.
            if state.get("bursts_enqueued", 0) < max_bursts and not state.get("stop_requested"):
                was_in_burst = bool(getattr(detector, "_in_burst", False))
                fb = detector.flush()
                if fb is not None:
                    det_mono, det_utc = _stamp()
                    if (not was_in_burst) and int(fb.start_sample) == 0 and int(fb.end_sample) < processed:
                        emission = "continuous_fallback_flush"
                    else:
                        emission = "stream_flush"
                    register(fb, emission, det_mono, det_utc)
            if stopped is None:
                stopped = "end_of_capture"
            state["stopped_reason"] = stopped
            if state.get("bursts_enqueued", 0) >= max_bursts and stopped != "end_of_capture":
                state["stopped_reason"] = "max_bursts_reached" if stopped == "max_bursts_reached" else stopped
        except Exception as exc:
            state["producer_error"] = f"{type(exc).__name__}: {exc}"
            if stopped is None:
                stopped = "error"
            state["stopped_reason"] = stopped
        finally:
            state["first_chunk_utc"] = first_chunk_utc
            state["last_chunk_utc"] = last_chunk_utc
            state["t0_epoch"] = state.get("t0_epoch", time.time())
            state["t1_mono"] = time.perf_counter()
            state["done_event"].set()

    def _consumer(
        self,
        state: Dict[str, Any],
        progress_callback: Optional[Callable[[Dict[str, Any]], None]],
    ) -> None:
        burst_q: BoundedBurstQueue = state["burst_q"]
        rows_by_id: Dict[str, Dict[str, Any]] = state["rows_by_id"]
        done_event: threading.Event = state["done_event"]
        t0_mono = state.get("t0_mono")
        spec: SourceSpec = state["spec"]
        while True:
            b = burst_q.get(timeout=0.05)
            if b is None:
                if done_event.is_set() and burst_q.qsize() == 0:
                    break
                continue
            row = rows_by_id.get(b.burst_id)
            if row is None:
                continue
            a_mono, a_utc = _stamp()
            row["analysis_start_mono"] = a_mono
            row["analysis_start_utc"] = a_utc
            row["status"] = "ANALYZING"
            row["status_history"].append({"status": "ANALYZING", "timestamp_utc": a_utc})
            try:
                analysis = self._analyze_burst(b, row)
            except Exception as exc:
                err = f"{type(exc).__name__}: {exc}"
                tr_mono, tr_utc = _stamp()
                row["_failure_stamps"] = {"analysis_start_mono": a_mono, "analysis_start_utc": a_utc,
                                          "triage_ready_mono": tr_mono, "triage_ready_utc": tr_utc}
                row["status"] = "ERROR"
                row["error"] = err
                row["status_history"].append({"status": "ERROR", "timestamp_utc": tr_utc, "detail": err})
                state["burst_records"][b.burst_id] = self._finalize_failure(row, err, t0_mono)
                _emit(progress_callback, {"event": "burst_error", "source_id": spec.source_id,
                                          "burst_id": b.burst_id, "error": err})
                continue
            record = self._finalize_success(row, analysis, t0_mono)
            state["burst_records"][b.burst_id] = record
            state["bursts_triaged"] = int(state.get("bursts_triaged", 0)) + 1
            _emit(progress_callback, {
                "event": "burst_triaged", "source_id": spec.source_id, "burst_id": b.burst_id,
                "estimated_modulation": record["triage_card"]["estimated_modulation"],
                "estimated_symbol_rate_hz": record["triage_card"]["estimated_symbol_rate_hz"],
                "capture_completion_to_triage_ms": record["timing"]["capture_completion_to_triage_ms"],
                "queue_wait_ms": record["timing"]["queue_wait_ms"],
                "within_10s_sla": record["timing"]["within_10s_sla"],
            })
        state["consumer_done_mono"] = time.perf_counter()

    # -- generic streaming runner -----------------------------------------
    def _run_streaming(
        self,
        spec: SourceSpec,
        classification: str,
        fs: float,
        cf: Optional[float],
        chunk_iter_factory: Callable[[], Iterable[IQChunk]],
        probe: Optional[Dict[str, Any]],
        provenance: Dict[str, Any],
        input_info: Dict[str, Any],
        progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        live_source_obj: Any = None,
    ) -> Dict[str, Any]:
        run_start = time.perf_counter()
        burst_q = BoundedBurstQueue(maxsize=64)
        detector = StreamingBurstDetector(
            threshold_db=float(spec.threshold_db),
            min_burst_samples=int(spec.min_burst_samples),
            max_burst_samples=int(spec.max_burst_samples),
            hangover_chunks=int(spec.hangover_chunks),
        )
        state: Dict[str, Any] = {
            "spec": spec, "fs": float(fs), "detector": detector, "burst_q": burst_q,
            "ring": IQRingBuffer(capacity_samples=max(262144, int(spec.chunk_samples) * 8)),
            "power": _PowerAccumulator(float(fs), block_ms=20.0),
            "chunk_log": [], "rows": [], "rows_by_id": {}, "burst_records": {},
            "burst_buffers": {}, "bursts_enqueued": 0, "bursts_triaged": 0,
            "queue_dropped": 0, "queue_depth_observed": 0,
            "chunks_processed": 0, "samples_processed": 0,
            "producer_error": None, "stopped_reason": None, "done_event": threading.Event(),
            "preview_parts": [], "preview_samples": 0,
            "input_samples": int(input_info.get("samples") or 0),
            "t0_mono": None, "t0_utc": None, "t0_epoch": time.time(),
        }
        t_epoch = time.time()
        producer = threading.Thread(
            target=self._producer,
            args=(spec, classification, float(fs), cf, chunk_iter_factory, state, progress_callback),
            name=f"r1-producer-{spec.source_id}", daemon=True,
        )
        # Capture epoch near t0 so capture-interval ISO timestamps line up with the wall clock.
        state["t0_epoch"] = t_epoch
        producer.start()
        self._consumer(state, progress_callback)
        producer.join(timeout=30.0)
        run_end = time.perf_counter()
        t0_mono = state.get("t0_mono")
        t0_epoch = state.get("t0_epoch", t_epoch)
        rows: List[Dict[str, Any]] = state["rows"]
        records: List[Dict[str, Any]] = []
        for row in rows:
            rec = state["burst_records"].get(row["burst_id"])
            if rec is None:
                if row.get("status") == "DROPPED":
                    rec = {"burst_id": row["burst_id"], "source_id": row["source_id"], "capture_id": row["capture_id"],
                           "burst_index": row["burst_index"], "status": "DROPPED", "emission": row.get("emission"),
                           "timing": {"burst_arrival_utc": row.get("burst_arrival_utc"),
                                      "capture_completion_utc": row.get("capture_completion_utc"),
                                      "detection_utc": row.get("detected_utc"),
                                      "queue_entry_utc": row.get("queue_entry_utc"),
                                      "queue_wait_ms": None, "within_10s_sla": None, "error": row.get("error")},
                           "triage": None, "triage_card": None,
                           "model_evidence": {"error": row.get("error")},
                           "queue": self._public_queue_row(row, t0_mono)}
                else:
                    rec = self._finalize_failure(row, row.get("error") or "burst was not analysed", t0_mono)
            records.append(rec)
        queue_rows = [self._public_queue_row(row, t0_mono) for row in rows]
        triage_cards = [b["triage_card"] for b in records if b.get("triage_card")]
        triaged = [b for b in records if b.get("status") == "TRIAGE_READY" and b.get("triage_card")]

        # Signal evidence ---------------------------------------------------
        power_section = state["power"].finalize()
        floor_series = list(state.get("floor_series") or [])
        final_floor_pwr = getattr(detector, "_noise_floor_pwr", None)
        if floor_series:
            fvals = [float(x["noise_floor_dbfs"]) for x in floor_series]
            noise_floor_dbfs = round(float(np.median(fvals)), 2)
            threshold_dbfs = round(noise_floor_dbfs + float(spec.threshold_db), 2)
            floor_final_dbfs = round(float(fvals[-1]), 2)
            floor_min_dbfs = round(float(np.min(fvals)), 2)
            floor_max_dbfs = round(float(np.max(fvals)), 2)
        else:
            floor_pwr = final_floor_pwr
            if floor_pwr is None or not np.isfinite(floor_pwr) or floor_pwr <= 0:
                pv = power_section.get("power_dbfs") or []
                floor_pwr = float(10.0 ** (float(np.percentile(pv, 20)) / 10.0)) if pv else 1e-12
            noise_floor_dbfs = round(float(10.0 * np.log10(max(float(floor_pwr), 1e-15))), 2)
            threshold_dbfs = round(noise_floor_dbfs + float(spec.threshold_db), 2)
            floor_final_dbfs = noise_floor_dbfs
            floor_min_dbfs = noise_floor_dbfs
            floor_max_dbfs = noise_floor_dbfs
            floor_series = [{"t_ms": 0.0, "noise_floor_dbfs": noise_floor_dbfs, "threshold_dbfs": threshold_dbfs}]
        power_section["noise_floor_dbfs"] = noise_floor_dbfs
        power_section["noise_floor_final_dbfs"] = floor_final_dbfs
        power_section["noise_floor_min_dbfs"] = floor_min_dbfs
        power_section["noise_floor_max_dbfs"] = floor_max_dbfs
        power_section["threshold_db"] = float(spec.threshold_db)
        power_section["threshold_dbfs"] = threshold_dbfs
        power_section["noise_floor_series"] = {
            "t_ms": [x["t_ms"] for x in floor_series],
            "noise_floor_dbfs": [x["noise_floor_dbfs"] for x in floor_series],
            "threshold_dbfs": [x["threshold_dbfs"] for x in floor_series],
            "source": "StreamingBurstDetector running noise floor sampled at each chunk (per-chunk estimate)",
        }
        power_section["note"] = ("noise_floor_dbfs / threshold_dbfs are the MEDIAN of the detector's time-varying running floor (and floor + threshold_db) "
                                 "over the stream; the full per-chunk series is in noise_floor_series. final/min/max show how the floor adapted "
                                 "(important for continuous signals such as POCSAG where the baseline power becomes the floor).")
        preview_source = "file probe (same capture loaded by the streaming pipeline)"
        waveform_preview = None
        if spec.kind == "live_sdr":
            parts = state.get("preview_parts") or []
            if parts:
                waveform_preview = _waveform_preview(np.concatenate(parts), float(fs))
                preview_source = "streamed live chunks (decimated)"
        if waveform_preview is None and probe is not None and probe.get("waveform_preview"):
            waveform_preview = probe["waveform_preview"]
        if waveform_preview is None:
            waveform_preview = {"sample_rate_hz": float(fs), "samples_total": 0, "preview_points": 0,
                                "stride_samples": 0, "t_ms": [], "i": [], "q": [], "amplitude": []}
            preview_source = "unavailable"
        waveform_preview["source"] = preview_source
        burst_regions = [
            {
                "burst_id": b["burst_id"], "burst_index": b.get("burst_index"),
                "start_sample": b["timing"].get("burst_start_sample"),
                "end_sample": b["timing"].get("burst_end_sample"),
                "start_ms": next((r["start_ms"] for r in rows if r["burst_id"] == b["burst_id"]), None),
                "end_ms": next((r["end_ms"] for r in rows if r["burst_id"] == b["burst_id"]), None),
                "duration_ms": next((r["duration_ms"] for r in rows if r["burst_id"] == b["burst_id"]), None),
                "estimated_snr_db": next((r["estimated_snr_db"] for r in rows if r["burst_id"] == b["burst_id"]), None),
                "emission": b.get("emission"),
            }
            for b in records
        ]
        samples_processed = int(state.get("samples_processed", 0))
        chunks_processed = int(state.get("chunks_processed", 0))
        replay_duration_s = round(samples_processed / float(fs), 3) if fs > 0 else 0.0
        stream_wall = state.get("t1_mono", run_end) - (t0_mono if t0_mono is not None else run_end)
        total_run_wall = run_end - run_start
        replay_speed_ratio = round(replay_duration_s / stream_wall, 3) if stream_wall > 0 and spec.pace_realtime and spec.kind != "live_sdr" else None
        timing_ok = [b["timing"]["capture_completion_to_triage_ms"] for b in triaged if b["timing"].get("capture_completion_to_triage_ms") is not None]
        within_count = sum(1 for b in triaged if b["timing"].get("within_10s_sla"))
        mods = Counter(c.get("estimated_modulation", "UNKNOWN") for c in triage_cards)
        dominant_mod = mods.most_common(1)[0][0] if mods else "NONE"

        def _mean(vals: Sequence[Optional[float]]) -> Optional[float]:
            v = [float(x) for x in vals if x is not None]
            return round(float(np.mean(v)), 2) if v else None

        def _med(vals: Sequence[Optional[float]]) -> Optional[float]:
            v = [float(x) for x in vals if x is not None]
            return round(float(np.median(v)), 2) if v else None

        arr_lat = [b["timing"].get("arrival_to_triage_ms") for b in triaged]
        compute_lat = [b["timing"].get("triage_compute_ms") for b in triaged]
        queue_lat = [b["timing"].get("queue_wait_ms") for b in triaged]
        summary = {
            "bursts_detected": len(rows),
            "bursts_triaged": len(triaged),
            "bursts_within_10s_sla": int(within_count),
            "all_within_10s_sla": bool(triaged) and within_count == len(triaged) and len(triaged) == len(rows),
            "dominant_modulation": dominant_mod,
            "modulations": dict(mods),
            "mean_capture_completion_to_triage_ms": _mean(timing_ok),
            "median_capture_completion_to_triage_ms": _med(timing_ok),
            "max_capture_completion_to_triage_ms": round(max(timing_ok), 2) if timing_ok else None,
            "mean_arrival_to_triage_ms": _mean(arr_lat),
            "max_arrival_to_triage_ms": round(max([x for x in arr_lat if x is not None]), 2) if any(x is not None for x in arr_lat) else None,
            "mean_triage_compute_ms": _mean(compute_lat),
            "max_queue_wait_ms": round(max([x for x in queue_lat if x is not None]), 2) if any(x is not None for x in queue_lat) else None,
            "queue_dropped": int(state.get("queue_dropped", 0)),
            "queue_max_depth_observed": int(state.get("queue_depth_observed", 0)),
            "chunks_processed": chunks_processed,
            "samples_processed": samples_processed,
            "replay_duration_s": replay_duration_s,
            "stream_wall_duration_s": round(stream_wall, 3),
            "total_run_wall_duration_s": round(total_run_wall, 3),
            "replay_speed_ratio": replay_speed_ratio,
            "stopped_reason": state.get("stopped_reason"),
            "producer_error": state.get("producer_error"),
            "burst_cap": int(spec.max_bursts),
        }
        producer_error = state.get("producer_error")
        if producer_error:
            status_state = "ERROR"
            status_msg = f"Streaming failed: {producer_error}"
        elif len(rows) == 0:
            status_state = "COMPLETE"
            status_msg = "Stream completed; no bursts were auto-detected by the energy detector (no manual cropping was applied)."
        elif len(triaged) == 0:
            status_state = "ERROR"
            status_msg = "Bursts were detected but none could be triaged (see burst errors)."
        else:
            status_state = "COMPLETE"
            status_msg = f"Stream completed; {len(triaged)}/{len(rows)} detected bursts triaged."

        live_stats = None
        if live_source_obj is not None and hasattr(live_source_obj, "stats"):
            live_stats = dict(live_source_obj.stats)
        live_evidence: Optional[Dict[str, Any]] = None
        if live_stats is not None:
            observed = live_stats.get("observed_sample_rate_hz")
            input_info["samples"] = samples_processed
            input_info["duration_s"] = replay_duration_s
            input_info["captured_samples_received"] = live_stats.get("samples_received")
            provenance["capture_started_utc"] = live_stats.get("capture_started_utc")
            provenance["capture_ended_utc"] = live_stats.get("capture_ended_utc")
            provenance["first_iq_utc"] = live_stats.get("first_iq_utc")
            provenance["last_iq_utc"] = live_stats.get("last_iq_utc")
            provenance["observed_sample_rate_hz"] = observed
            provenance["remote_network_sdr"] = bool(live_stats.get("provider") == "kiwisdr")
            live_evidence = {
                "provider": live_stats.get("provider"),
                "host": live_stats.get("host"),
                "port": live_stats.get("port"),
                "scheme": live_stats.get("scheme"),
                "url": live_stats.get("url"),
                "freq_khz": live_stats.get("freq_khz"),
                "remote_network_sdr": bool(live_stats.get("provider") == "kiwisdr"),
                "local_rtl_sdr": bool(live_stats.get("provider") == "rtl"),
                "label": ("LIVE SDR (remote public KiwiSDR receive-only; not local RTL-SDR)"
                          if live_stats.get("provider") == "kiwisdr" else "LIVE SDR (attached RTL-SDR)"),
                "capture_started_utc": live_stats.get("capture_started_utc"),
                "capture_ended_utc": live_stats.get("capture_ended_utc"),
                "first_iq_utc": live_stats.get("first_iq_utc"),
                "last_iq_utc": live_stats.get("last_iq_utc"),
                "samples_received": live_stats.get("samples_received"),
                "samples_processed": samples_processed,
                "frames_received": live_stats.get("frames_received"),
                "chunks_processed": chunks_processed,
                "iq_duration_s": live_stats.get("iq_duration_s"),
                "iq_span_s": live_stats.get("iq_span_s"),
                "observed_sample_rate_hz": observed,
                "sample_rate_ratio": round(float(observed) / float(fs), 4) if (observed and fs) else None,
                "mean_power_dbfs": live_stats.get("mean_power_dbfs"),
                "first_samples_sha256": live_stats.get("first_samples_sha256"),
                "message": (f"Live IQ streamed over {live_stats.get('scheme', 'ws')} from {live_stats.get('host')}:{live_stats.get('port')} "
                            f"at {live_stats.get('freq_khz')} kHz; {live_stats.get('samples_received')} IQ samples received in "
                            f"{live_stats.get('elapsed_s')} s wall time."),
                "live_check": {
                    "samples_nonzero": bool(samples_processed > 0),
                    "received_iq_rate_matches_12khz": bool(observed and 0.85 <= float(observed) / float(fs) <= 1.15),
                    "distinct_from_other_live_sources": None,  # filled by the demo assembler
                },
            }
            provenance["capture_started_utc"] = live_stats.get("capture_started_utc")
            provenance["capture_ended_utc"] = live_stats.get("capture_ended_utc")

        source_doc: Dict[str, Any] = {
            "source_id": spec.source_id,
            "transmission_slot": spec.transmission_slot,
            "label": spec.label,
            "classification": classification,
            "source_type": spec.kind,
            "is_live_rf": bool(classification == CLASSIFICATION_LIVE_SDR),
            "is_synthetic": bool(classification == CLASSIFICATION_SYNTHETIC_TEST_CAPTURE),
            "description": spec.description,
            "provenance": provenance,
            "input": input_info,
            "status": {"state": status_state, "message": status_msg, "producer_error": producer_error},
            "streaming": {
                "chunk_samples": int(spec.chunk_samples),
                "chunks_processed": chunks_processed,
                "samples_processed": samples_processed,
                "replay_duration_s": replay_duration_s,
                "input_duration_s": input_info.get("duration_s"),
                "paced_realtime": bool(spec.pace_realtime and spec.kind != "live_sdr"),
                "pace_note": ("Chunks are released at t0 + end_sample/sample_rate, i.e. replay is paced to the original capture rate."
                              if (spec.pace_realtime and spec.kind != "live_sdr") else
                              ("Live SDR chunks arrive at their real receive time." if spec.kind == "live_sdr" else "Unpaced file replay.")),
                "stream_wall_duration_s": round(stream_wall, 3),
                "total_run_wall_duration_s": round(total_run_wall, 3),
                "replay_speed_ratio": replay_speed_ratio,
                "max_bursts": int(spec.max_bursts),
                "max_duration_s": spec.max_duration_s,
                "stopped_reason": state.get("stopped_reason"),
                "queue_maxsize": 64,
                "queue_max_depth_observed": int(state.get("queue_depth_observed", 0)),
                "queue_dropped": int(state.get("queue_dropped", 0)),
                "first_chunk_utc": state.get("first_chunk_utc"),
                "last_chunk_utc": state.get("last_chunk_utc"),
                "live_source_stats": live_stats,
            },
            "detector": {
                "implementation": "phase2.streaming.burst_queue.StreamingBurstDetector",
                "threshold_db": float(spec.threshold_db),
                "min_burst_samples": int(spec.min_burst_samples),
                "max_burst_samples": int(spec.max_burst_samples),
                "hangover_chunks": int(spec.hangover_chunks),
                "manual_cropping": False,
                "note": ("Sensitivity settings only; burst start/end are chosen automatically by the energy/squelch detector. "
                         "Bursts reaching max_burst_samples are emitted as max_burst_length; bursts ending below threshold are "
                         "emitted after hangover_chunks; in-progress bursts at end of stream are emitted as stream_flush; a "
                         "continuous signal with no threshold crossing is emitted once as continuous_fallback_flush."),
            },
            "signal": {
                "waveform_preview": waveform_preview,
                "power_vs_time": power_section,
                # Convenience alias of power_vs_time.noise_floor_series (top-level schema compatibility).
                "noise_floor_series": power_section.get("noise_floor_series"),
                "noise_floor_dbfs": noise_floor_dbfs,
                "threshold_db": float(spec.threshold_db),
                "threshold_dbfs": threshold_dbfs,
                "burst_regions": burst_regions,
                "burst_count": len(rows),
            },
            "queue_rows": queue_rows,
            "bursts": records,
            "triage_cards": triage_cards,
            "summary": summary,
            "live": live_evidence is not None,
        }
        if live_evidence is not None:
            source_doc["live_evidence"] = live_evidence
        return source_doc

    # -- file source -------------------------------------------------------
    def _probe_capture(self, spec: SourceSpec) -> Dict[str, Any]:
        path = _resolve_path(spec.path, self.root)
        if path is None or not Path(path).is_file():
            raise FileNotFoundError(f"Capture file not found: {path}")
        path = Path(path)
        sha = _sha256_file(path)
        fmt_str, fmt_details = _describe_format(path)
        from astra_cli.analyze import load_iq_file

        iq, fs = load_iq_file(path, sample_rate_hint=spec.sample_rate_hz)
        n = int(len(iq))
        duration = round(n / float(fs), 4) if fs > 0 else 0.0
        cf = spec.center_freq_hz
        if cf is None and fmt_details:
            cf = fmt_details.get("center_freq_hz")
        expected = (spec.provenance or {}).get("expected_sha256")
        sha_ok = (sha == expected) if expected else None
        return {
            "path": path,
            "file": _rel_path(path, self.root),
            "format": fmt_str,
            "format_details": fmt_details,
            "sha256": sha,
            "sha256_expected": expected,
            "sha256_matches_manifest": sha_ok,
            "sample_rate_hz": float(fs),
            "center_freq_hz": float(cf) if cf is not None else None,
            "samples": n,
            "duration_s": duration,
            "waveform_preview": _waveform_preview(iq, float(fs)),
        }

    def _run_file_source(self, spec: SourceSpec, classification: str,
                         progress_callback: Optional[Callable[[Dict[str, Any]], None]]) -> Dict[str, Any]:
        try:
            probe = self._probe_capture(spec)
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            return self._unavailable_source_doc(spec, classification, "ERROR", f"Capture could not be loaded: {err}")
        fs = float(probe["sample_rate_hz"])
        cf = probe.get("center_freq_hz")
        path = probe["path"]
        provenance = {
            "source_url": spec.source_url or None,
            "source_page_url": spec.source_page_url or None,
            "recording_device": spec.recording_device or None,
            "recording_date": spec.recording_date or None,
            "center_freq_hz": cf,
            "center_freq_note": (spec.provenance or {}).get("center_freq_note"),
            "sample_rate_hz": fs,
            "sample_rate_note": (spec.provenance or {}).get("sample_rate_note"),
            "duration_s": probe["duration_s"],
            "license": spec.license or None,
            "attribution": spec.attribution or None,
            "sha256": probe["sha256"],
            "sha256_matches_manifest": probe.get("sha256_matches_manifest"),
            "local_file": probe["file"],
            "original_filename": (spec.provenance or {}).get("original_filename"),
            "format_detected": probe["format"],
            "uploader": (spec.provenance or {}).get("uploader"),
            "upload_date": (spec.provenance or {}).get("upload_date"),
            "archive_url": (spec.provenance or {}).get("archive_url"),
            "original_archive_sha256": (spec.provenance or {}).get("original_archive_sha256"),
            "notes": spec.notes or None,
            "real_ota_recording": bool(classification == CLASSIFICATION_RECORDED_OTA_REPLAY),
            "is_synthetic": bool(classification == CLASSIFICATION_SYNTHETIC_TEST_CAPTURE),
        }
        input_info = {
            "file": probe["file"],
            "format": probe["format"],
            "format_details": probe["format_details"],
            "sha256": probe["sha256"],
            "sample_rate_hz": fs,
            "center_freq_hz": cf,
            "samples": probe["samples"],
            "duration_s": probe["duration_s"],
            "waveform_preview_source": "file probe (same file loaded by streaming pipeline)",
        }

        def factory() -> Iterable[IQChunk]:
            src = DeclaredOTASource(
                file_path=path,
                sample_rate_hint=spec.sample_rate_hz,
                center_freq_hz=float(cf) if cf is not None else 0.0,
                source_id=spec.source_id,
                chunk_samples=int(spec.chunk_samples),
                pace_realtime=False,
            )
            return src.stream_chunks()

        return self._run_streaming(spec, classification, fs, cf, factory, probe, provenance, input_info,
                                   progress_callback=progress_callback, live_source_obj=None)

    # -- live source -------------------------------------------------------
    def _unavailable_source_doc(self, spec: SourceSpec, classification: str, state: str, message: str) -> Dict[str, Any]:
        provenance = {
            "source_url": spec.source_url or None,
            "source_page_url": spec.source_page_url or None,
            "recording_device": spec.recording_device or None,
            "recording_date": spec.recording_date or None,
            "center_freq_hz": spec.center_freq_hz,
            "sample_rate_hz": spec.sample_rate_hz,
            "license": spec.license or None,
            "attribution": spec.attribution or None,
            "notes": spec.notes or None,
            "real_ota_recording": False,
            "is_synthetic": bool(classification == CLASSIFICATION_SYNTHETIC_TEST_CAPTURE),
        }
        input_info = {"file": None, "format": "live", "sha256": None, "sample_rate_hz": spec.sample_rate_hz,
                      "center_freq_hz": spec.center_freq_hz, "samples": 0, "duration_s": 0.0}
        return {
            "source_id": spec.source_id, "transmission_slot": spec.transmission_slot, "label": spec.label,
            "classification": classification, "source_type": spec.kind,
            "is_live_rf": bool(classification == CLASSIFICATION_LIVE_SDR),
            "is_synthetic": bool(classification == CLASSIFICATION_SYNTHETIC_TEST_CAPTURE),
            "description": spec.description,
            "provenance": provenance, "input": input_info,
            "status": {"state": state, "message": message, "producer_error": message},
            "streaming": {"chunk_samples": int(spec.chunk_samples), "chunks_processed": 0, "samples_processed": 0,
                          "replay_duration_s": 0.0, "input_duration_s": None,
                          "paced_realtime": False, "stream_wall_duration_s": 0.0,
                          "total_run_wall_duration_s": 0.0, "replay_speed_ratio": None,
                          "max_bursts": int(spec.max_bursts), "max_duration_s": spec.max_duration_s,
                          "stopped_reason": "unavailable", "queue_maxsize": 64, "queue_max_depth_observed": 0,
                          "queue_dropped": 0, "first_chunk_utc": None, "last_chunk_utc": None,
                          "live_source_stats": None},
            "detector": {"implementation": "phase2.streaming.burst_queue.StreamingBurstDetector",
                         "threshold_db": float(spec.threshold_db), "min_burst_samples": int(spec.min_burst_samples),
                         "max_burst_samples": int(spec.max_burst_samples), "hangover_chunks": int(spec.hangover_chunks),
                         "manual_cropping": False},
            "signal": {"waveform_preview": {"sample_rate_hz": spec.sample_rate_hz, "samples_total": 0,
                                            "preview_points": 0, "stride_samples": 0, "t_ms": [], "i": [], "q": [],
                                            "amplitude": [], "source": "unavailable"},
                       "power_vs_time": {"block_ms": 20.0, "t_ms": [], "power_dbfs": [], "points": 0,
                                         "source": "unavailable", "noise_floor_dbfs": None,
                                         "threshold_db": float(spec.threshold_db), "threshold_dbfs": None},
                       "noise_floor_series": {"t_ms": [], "noise_floor_dbfs": [], "threshold_dbfs": [], "source": "unavailable"},
                       "noise_floor_dbfs": None, "threshold_db": float(spec.threshold_db),
                       "threshold_dbfs": None, "burst_regions": [], "burst_count": 0},
            "queue_rows": [], "bursts": [], "triage_cards": [],
            "summary": {"bursts_detected": 0, "bursts_triaged": 0, "bursts_within_10s_sla": 0,
                        "all_within_10s_sla": False, "dominant_modulation": "NONE", "modulations": {},
                        "mean_capture_completion_to_triage_ms": None, "median_capture_completion_to_triage_ms": None,
                        "max_capture_completion_to_triage_ms": None, "mean_arrival_to_triage_ms": None,
                        "max_arrival_to_triage_ms": None, "mean_triage_compute_ms": None,
                        "max_queue_wait_ms": None, "queue_dropped": 0, "queue_max_depth_observed": 0,
                        "chunks_processed": 0, "samples_processed": 0, "replay_duration_s": 0.0,
                        "stream_wall_duration_s": 0.0, "total_run_wall_duration_s": 0.0,
                        "replay_speed_ratio": None, "stopped_reason": "unavailable",
                        "producer_error": message, "burst_cap": int(spec.max_bursts)},
        }

    def _run_live_source(self, spec: SourceSpec, classification: str,
                         progress_callback: Optional[Callable[[Dict[str, Any]], None]]) -> Dict[str, Any]:
        provider = str(spec.provider or "rtl").lower()
        live_probe = probe_live_sdr(probe_pnp=(provider == "rtl"), probe_kiwisdr=False)
        if provider == "kiwisdr":
            host = spec.kiwi_host
            port = int(spec.kiwi_port)
            freq_khz = float(spec.kiwi_freq_khz or (spec.center_freq_hz or 0.0) / 1000.0)
            if not host:
                hint = (live_probe.get("kiwisdr") or {}).get("live_source_spec_hint") or {}
                host = hint.get("kiwi_host", "")
                port = int(hint.get("kiwi_port", port))
                freq_khz = float(hint.get("kiwi_freq_khz", freq_khz))
            if not host:
                return self._unavailable_source_doc(
                    spec, classification, "UNAVAILABLE",
                    "No KiwiSDR host configured (pass kiwi_host or use a probed host). Live KiwiSDR probe was not run here.")
            fs = 12000.0
            cf = freq_khz * 1000.0
            src = _KiwiSDRChunkSource(host=host, port=port, freq_khz=freq_khz,
                                      chunk_samples=int(spec.chunk_samples),
                                      max_duration_s=float(spec.max_duration_s or 3.5),
                                      use_tls=bool(spec.kiwi_use_tls), source_id=spec.source_id,
                                      sample_rate_hz=fs,
                                      timeout_s=float(spec.max_duration_s or 3.5) + 9.0)
            spec.sample_rate_hz = fs
            spec.center_freq_hz = cf
            provenance = {"provider": "kiwisdr", "kiwi_host": host, "kiwi_port": port,
                          "kiwi_freq_khz": freq_khz, "kiwi_use_tls": bool(spec.kiwi_use_tls),
                          "source_url": f"{src.scheme}://{host}:{port}/kiwi/<timestamp>/SND",
                          "recording_device": f"KiwiSDR {host}:{port} (live internet SDR)",
                          "recording_date": _utc_now_iso(), "center_freq_hz": cf, "sample_rate_hz": fs,
                          "notes": "LIVE SDR: real live RF IQ received over the KiwiSDR WebSocket protocol.",
                          "real_ota_recording": False, "is_synthetic": False}
            input_info = {"file": None, "format": "live KiwiSDR WebSocket IQ (12 kHz complex baseband)",
                          "sha256": None, "sample_rate_hz": fs, "center_freq_hz": cf,
                          "samples": None, "duration_s": None, "waveform_preview_source": "streamed live chunks"}
            doc = self._run_streaming(spec, classification, fs, cf, lambda: src.stream_chunks(), None,
                                      provenance, input_info, progress_callback=progress_callback,
                                      live_source_obj=src)
            return doc
        # RTL-SDR path
        rtl = live_probe.get("rtl_sdr") or {}
        if not rtl.get("available"):
            msg = ("RTL-SDR unavailable: " + str(rtl.get("error") or "no RTL-SDR backend/device detected") +
                   ". No live RF was captured; no SDR hardware was fabricated.")
            doc = self._unavailable_source_doc(spec, classification, "UNAVAILABLE", msg)
            doc["provenance"]["provider"] = "rtl"
            doc["provenance"]["live_probe"] = rtl
            return doc
        fs = float(spec.rtl_sample_rate_hz)
        cf = float(spec.rtl_freq_hz or spec.center_freq_hz or 100_000_000.0)
        spec.center_freq_hz = cf
        spec.sample_rate_hz = fs
        src = _RtlSDRChunkSource(center_freq_hz=cf, sample_rate_hz=fs, gain=spec.rtl_gain,
                                 chunk_samples=int(spec.chunk_samples), max_duration_s=float(spec.max_duration_s or 3.0),
                                 source_id=spec.source_id)
        provenance = {"provider": "rtl", "rtl_freq_hz": cf, "rtl_sample_rate_hz": fs,
                      "recording_device": "RTL-SDR (pyrtlsdr)", "recording_date": _utc_now_iso(),
                      "center_freq_hz": cf, "sample_rate_hz": fs,
                      "notes": "LIVE SDR: real live RF IQ from an attached RTL-SDR.",
                      "real_ota_recording": False, "is_synthetic": False}
        input_info = {"file": None, "format": "live RTL-SDR IQ", "sha256": None, "sample_rate_hz": fs,
                      "center_freq_hz": cf, "samples": None, "duration_s": None,
                      "waveform_preview_source": "streamed live chunks"}
        return self._run_streaming(spec, classification, fs, cf, lambda: src.stream_chunks(), None,
                                   provenance, input_info, progress_callback=progress_callback,
                                   live_source_obj=src)

    # -- public run methods ------------------------------------------------
    def run_source(self, spec: Any, progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
        """Run one source end-to-end (stream -> detect -> queue -> triage -> evidence) and return its source dict."""
        with self._run_lock:
            if isinstance(spec, dict):
                spec = source_spec_from_dict(spec, root=self.root)
            elif not isinstance(spec, SourceSpec):
                raise TypeError("spec must be a SourceSpec or dict")
            self.warmup()
            classification = _enforce_classification(spec, self.root)
            if spec.kind == "live_sdr":
                return self._run_live_source(spec, classification, progress_callback)
            return self._run_file_source(spec, classification, progress_callback)

    def run_sources(self, specs: Sequence[Any],
                    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None) -> List[Dict[str, Any]]:
        """Run several sources sequentially, emitting source_start/source_done progress events."""
        out: List[Dict[str, Any]] = []
        total = len(specs)
        for i, sp in enumerate(specs):
            s = source_spec_from_dict(sp, root=self.root) if isinstance(sp, dict) else sp
            _emit(progress_callback, {"event": "source_start", "source_id": getattr(s, "source_id", "?"),
                                      "source_index": i, "source_total": total})
            t0 = time.perf_counter()
            res = self.run_source(s, progress_callback=progress_callback)
            _emit(progress_callback, {"event": "source_done", "source_id": res.get("source_id"),
                                      "bursts_detected": res["summary"].get("bursts_detected", 0),
                                      "bursts_triaged": res["summary"].get("bursts_triaged", 0),
                                      "classification": res.get("classification"),
                                      "elapsed_s": round(time.perf_counter() - t0, 2)})
            out.append(res)
        return out


# ---------------------------------------------------------------------------
# Artifact assembly / requirements / latency stats
# ---------------------------------------------------------------------------

def _environment(root: Path, warmup_info: Optional[Dict[str, Any]], device: str) -> Dict[str, Any]:
    env: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "device": device,
        "torch": None, "numpy": None, "scipy": None,
        "git_commit": None, "git_dirty": None,
        "checkpoint_sha256": {},
        "model_warmup": warmup_info,
    }
    try:
        import torch

        env["torch"] = torch.__version__
    except Exception:
        pass
    try:
        import numpy as _np

        env["numpy"] = _np.__version__
    except Exception:
        pass
    try:
        import scipy as _sp

        env["scipy"] = _sp.__version__
    except Exception:
        pass
    try:
        proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(root), capture_output=True, text=True, timeout=10)
        if proc.returncode == 0:
            env["git_commit"] = proc.stdout.strip()
        proc2 = subprocess.run(["git", "status", "--porcelain"], cwd=str(root), capture_output=True, text=True, timeout=10)
        if proc2.returncode == 0:
            env["git_dirty"] = bool(proc2.stdout.strip())
    except Exception:
        pass
    for rel in CHECKPOINT_FILES:
        p = root / rel
        if p.is_file():
            try:
                env["checkpoint_sha256"][rel] = _sha256_file(p)
            except Exception:
                pass
    return env


def _latency_stats(real_sources: Sequence[Dict[str, Any]],
                   live_sources: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    recorded = list(real_sources or [])
    live = list(live_sources or [])
    all_sources = recorded + live
    metric_keys = [
        "detection_latency_ms", "queue_wait_ms", "dsp_latency_ms", "model_latency_ms",
        "rf_latency_ms", "fusion_latency_ms", "symbol_rate_latency_ms", "card_assembly_ms",
        "triage_compute_ms", "evidence_latency_ms", "capture_completion_to_triage_ms",
        "capture_completion_to_evidence_ms", "arrival_to_triage_ms", "arrival_to_evidence_ms",
        "full_burst_processing_ms",
    ]

    def _collect(sources: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        bursts: List[Dict[str, Any]] = []
        for s in sources:
            bursts.extend(s.get("bursts") or [])
        triaged = [b for b in bursts if b.get("status") == "TRIAGE_READY" and b.get("timing")]
        return bursts, triaged

    def _metrics(triaged: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        return {k: _stats([b["timing"].get(k) for b in triaged]) for k in metric_keys}

    def _group(sources: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
        bursts, triaged = _collect(sources)
        within = [b for b in triaged if b["timing"].get("within_10s_sla")]
        c2t = [b["timing"].get("capture_completion_to_triage_ms") for b in triaged
               if b["timing"].get("capture_completion_to_triage_ms") is not None]
        return {
            "n_sources": len(sources),
            "n_bursts": len(bursts),
            "n_triaged": len(triaged),
            "within_10s_count": len(within),
            "all_within_10s_sla": bool(triaged) and len(within) == len(triaged) and len(triaged) == len(bursts),
            "max_capture_completion_to_triage_ms": round(max(c2t), 2) if c2t else None,
            "capture_completion_to_triage_ms": _stats(c2t),
            "arrival_to_triage_ms": _stats([b["timing"].get("arrival_to_triage_ms") for b in triaged]),
            "queue_wait_ms": _stats([b["timing"].get("queue_wait_ms") for b in triaged]),
            "triage_compute_ms": _stats([b["timing"].get("triage_compute_ms") for b in triaged]),
        }

    bursts, triaged = _collect(all_sources)
    within = [b for b in triaged if b["timing"].get("within_10s_sla")]
    c2t = [b["timing"].get("capture_completion_to_triage_ms") for b in triaged
           if b["timing"].get("capture_completion_to_triage_ms") is not None]
    per_source: Dict[str, Any] = {}
    for s in all_sources:
        per_source[s["source_id"]] = {
            "transmission_slot": s.get("transmission_slot"),
            "classification": s.get("classification"),
            "bursts_detected": s["summary"].get("bursts_detected"),
            "bursts_triaged": s["summary"].get("bursts_triaged"),
            "bursts_within_10s_sla": s["summary"].get("bursts_within_10s_sla"),
            "max_capture_completion_to_triage_ms": s["summary"].get("max_capture_completion_to_triage_ms"),
            "max_arrival_to_triage_ms": s["summary"].get("max_arrival_to_triage_ms"),
            "mean_capture_completion_to_triage_ms": s["summary"].get("mean_capture_completion_to_triage_ms"),
            "max_queue_wait_ms": s["summary"].get("max_queue_wait_ms"),
            "dominant_modulation": s["summary"].get("dominant_modulation"),
            "replay_duration_s": s["streaming"].get("replay_duration_s"),
            "stream_wall_duration_s": s["streaming"].get("stream_wall_duration_s"),
            "replay_speed_ratio": s["streaming"].get("replay_speed_ratio"),
        }
    return {
        "scope": ("recorded OTA replay (3 transmissions) + live SDR transmissions (" + str(len(live)) + ")"
                  if live else "recorded OTA replay (3 transmissions)"),
        "n_bursts": len(bursts),
        "n_triaged": len(triaged),
        "n_errors": sum(1 for b in bursts if b.get("status") == "ERROR"),
        "n_dropped": sum(1 for b in bursts if b.get("status") == "DROPPED"),
        "target_ms": 10_000.0,
        "within_10s_count": len(within),
        "all_within_10s_sla": bool(triaged) and len(within) == len(triaged) and len(triaged) == len(bursts),
        "max_capture_completion_to_triage_ms": round(max(c2t), 2) if c2t else None,
        "metrics": _metrics(triaged),
        "by_group": {"recorded_ota_replay": _group(recorded), "live_sdr": _group(live)},
        "per_source": per_source,
        "latency_reference": ("All latencies are measured wall-clock values from monotonic timestamps captured during the real run. "
                              "capture_completion_to_triage is burst-last-sample-captured -> triage card available and includes "
                              "detection wait, queue wait, DSP and real model inference. arrival_to_triage additionally includes "
                              "the time between the burst's first and last sample being captured. Recorded OTA latencies are replay-time; "
                              "live SDR latencies are real receive-time."),
    }


def _live_summary(doc: Dict[str, Any]) -> Dict[str, Any]:
    ev = doc.get("live_evidence") or {}
    lc = ev.get("live_check") or {}
    return {
        "source_id": doc.get("source_id"),
        "transmission_slot": doc.get("transmission_slot"),
        "label": doc.get("label"),
        "classification": doc.get("classification"),
        "frequency_hz": (doc.get("provenance") or {}).get("center_freq_hz"),
        "freq_khz": ev.get("freq_khz"),
        "host": ev.get("host"),
        "port": ev.get("port"),
        "scheme": ev.get("scheme"),
        "remote_network_sdr": ev.get("remote_network_sdr"),
        "local_rtl_sdr": ev.get("local_rtl_sdr"),
        "capture_started_utc": ev.get("capture_started_utc"),
        "capture_ended_utc": ev.get("capture_ended_utc"),
        "first_iq_utc": ev.get("first_iq_utc"),
        "last_iq_utc": ev.get("last_iq_utc"),
        "samples_received": ev.get("samples_received"),
        "samples_processed": doc.get("streaming", {}).get("samples_processed"),
        "observed_sample_rate_hz": ev.get("observed_sample_rate_hz"),
        "sample_rate_ratio": ev.get("sample_rate_ratio"),
        "mean_power_dbfs": ev.get("mean_power_dbfs"),
        "first_samples_sha256": ev.get("first_samples_sha256"),
        "bursts_detected": doc.get("summary", {}).get("bursts_detected"),
        "bursts_triaged": doc.get("summary", {}).get("bursts_triaged"),
        "dominant_modulation": doc.get("summary", {}).get("dominant_modulation"),
        "max_capture_completion_to_triage_ms": doc.get("summary", {}).get("max_capture_completion_to_triage_ms"),
        "valid_for_r14": lc.get("valid_for_r14"),
        "validity_checks": lc,
        "status": (doc.get("status") or {}).get("state"),
    }


def _build_requirements(
    real_sources: Sequence[Dict[str, Any]],
    synthetic: Optional[Dict[str, Any]],
    live: Dict[str, Any],
    latency_stats: Dict[str, Any],
    live_probe_run: Optional[Dict[str, Any]],
    live_transmissions: Sequence[Dict[str, Any]],
    live_official: bool,
) -> Dict[str, Any]:
    recorded = list(real_sources or [])
    live_tx = list(live_transmissions or [])
    official_live = live_tx if live_official else []
    all_sources = recorded + official_live
    slots = {s.get("transmission_slot"): s for s in recorded if s.get("transmission_slot")}
    total_bursts = sum(s["summary"].get("bursts_detected", 0) for s in all_sources)
    total_triaged = sum(s["summary"].get("bursts_triaged", 0) for s in all_sources)
    per_source_bursts = {s["source_id"]: s["summary"].get("bursts_detected", 0) for s in all_sources}
    sources_complete = all(s["status"].get("state") == "COMPLETE" for s in recorded)
    provenance_ok = all(
        (s.get("provenance") or {}).get("source_url") and (s.get("provenance") or {}).get("sha256")
        and (s.get("provenance") or {}).get("sample_rate_hz") is not None
        and (s.get("provenance") or {}).get("format_detected")
        for s in recorded
    )
    sha_ok = all((s.get("provenance") or {}).get("sha256_matches_manifest") is not False for s in recorded)
    paced = all(bool(s["streaming"].get("paced_realtime")) for s in recorded)
    ratios = [s["streaming"].get("replay_speed_ratio") for s in recorded if s["streaming"].get("replay_speed_ratio") is not None]
    total_duration = round(sum(float(s["streaming"].get("replay_duration_s") or 0.0) for s in recorded), 3)
    total_wall = round(sum(float(s["streaming"].get("stream_wall_duration_s") or 0.0) for s in recorded), 3)
    live_tx_details = [_live_summary(s) for s in live_tx]
    official_live_details = [_live_summary(s) for s in official_live]
    live_ingest_ok = True
    if official_live:
        live_ingest_ok = all(
            int((s.get("live_evidence") or {}).get("samples_received") or 0) > 0
            and bool((s.get("live_evidence") or {}).get("host"))
            and (s.get("live_evidence") or {}).get("observed_sample_rate_hz") is not None
            for s in official_live
        )

    r11_status = "VERIFIED" if (len(recorded) >= 3 and sources_complete and provenance_ok and sha_ok and paced and live_ingest_ok) else "PARTIAL"
    r11_reason = ("Three declared real OTA recordings streamed into ASTRA in chunks, paced to their original capture rate; provenance manifest "
                  "verified (SHA-256 matched); waveform preview and power-vs-time captured. This is recorded OTA replay, not live RF.")
    if official_live:
        r11_reason += (f" Additionally, {len(official_live)} genuine live RF transmissions were streamed in real time from a remote public KiwiSDR "
                       f"network receiver (receive-only; not local RTL-SDR) at "
                       + ", ".join(f"{ev.get('freq_khz')} kHz" for ev in official_live_details) + ".")
    r11 = {
        "id": "R1.1",
        "title": R1_REQUIREMENT_TITLES["R1.1"],
        "target": ("A low-cost SDR or declared recorded OTA feed streams real IQ into ASTRA in near real time, "
                   "with provenance (source URL/device, date, center frequency, sample rate, duration, license/attribution, SHA-256) and a waveform/power view."),
        "status": r11_status,
        "target_met": r11_status == "VERIFIED",
        "status_reason": r11_reason if r11_status == "VERIFIED" else "Not all ingestion/provenance conditions were met; see measured values.",
        "measured": {
            "real_recorded_ota_sources_ingested": len(recorded),
            "distinct_real_recordings": len({(s.get("provenance") or {}).get("sha256") for s in recorded}),
            "transmission_slots": {k: v["source_id"] for k, v in slots.items()},
            "recorded_sources_complete": sources_complete,
            "recorded_provenance_complete": provenance_ok,
            "recorded_sha256_matches_manifest": sha_ok,
            "recorded_ota_replay_not_live_rf": True,
            "recorded_replay_paced_to_original_rate": paced,
            "replay_speed_ratio_by_source": {s["source_id"]: s["streaming"].get("replay_speed_ratio") for s in recorded},
            "replay_speed_ratio_min": min(ratios) if ratios else None,
            "replay_speed_ratio_max": max(ratios) if ratios else None,
            "total_recorded_input_duration_s": total_duration,
            "total_recorded_stream_wall_duration_s": total_wall,
            "waveform_preview_points": {s["source_id"]: s["signal"]["waveform_preview"].get("preview_points") for s in recorded},
            "power_vs_time_points": {s["source_id"]: s["signal"]["power_vs_time"].get("points") for s in recorded},
            "synthetic_reference_separated": bool(synthetic is not None),
            "synthetic_reference_classification": (synthetic or {}).get("classification"),
            "live_sdr_sources_official": len(official_live),
            "live_network_sdr": bool(official_live),
            "live_ingestion_ok": bool(live_ingest_ok),
            "live_transmissions": live_tx_details,
            "official_live_reception_demonstrated": bool(live_official),
        },
        "evidence": [
            "recordings/ota/manifest.json",
            "outputs/mentor_demo/r1_measurements.json",
            "outputs/mentor_demo/r1_measurements.json#live_transmissions",
            "outputs/mentor_demo/r1_waveforms.png",
            *[(s.get("provenance") or {}).get("local_file") for s in recorded if (s.get("provenance") or {}).get("local_file")],
        ],
        "limitations": ("Recorded OTA replay is not live RF reception. The three files are genuine off-air recordings downloaded from Sigidwiki "
                        "(produced by uploaders' SDR software; replay pacing is wall-clock scheduling, so recorded arrival times are replay times "
                        "rather than original air times). Live network SDR transmissions (if listed) come from a remote public KiwiSDR over the "
                        "internet, not from a local RTL-SDR."),
    }

    transitions_ok = True
    _required_transitions = ("DETECTED", "QUEUED", "ANALYZING", "TRIAGE_READY")
    for s in all_sources:
        q_by_id = {q.get("burst_id"): q for q in (s.get("queue_rows") or []) if q.get("burst_id")}
        for q in q_by_id.values():
            if q.get("status") == "TRIAGE_READY":
                sts = [h.get("status") for h in q.get("status_history", [])]
                if not all(x in sts for x in _required_transitions):
                    transitions_ok = False
        # Burst objects carry timing/triage; queue status history lives on queue_rows.
        # Fall back to an embedded queue block only when no queue row exists for a burst.
        for b in (s.get("bursts") or []):
            if b.get("status") == "TRIAGE_READY":
                q = q_by_id.get(b.get("burst_id")) or {}
                sts = [h.get("status") for h in (q.get("status_history") or (b.get("queue") or {}).get("status_history") or [])]
                if not all(x in sts for x in _required_transitions):
                    transitions_ok = False
    r12_ok = (total_bursts >= 3 and len(all_sources) >= 3 and total_triaged > 0
              and all(v >= 1 for v in per_source_bursts.values()) and transitions_ok)
    emissions = dict(Counter(b.get("emission") for s in all_sources for b in (s.get("bursts") or [])))
    live_bursts = sum(s["summary"].get("bursts_detected", 0) for s in official_live)
    r12 = {
        "id": "R1.2",
        "title": R1_REQUIREMENT_TITLES["R1.2"],
        "target": "Bursts are detected automatically from the streamed IQ without manual cropping and tracked through a real bounded processing queue with status transitions.",
        "status": r12_ok and "VERIFIED" or "PARTIAL",
        "target_met": bool(r12_ok),
        "status_reason": (f"{total_bursts} bursts were auto-detected across {len(all_sources)} streams (no manual cropping); every burst has a queue row "
                          f"with DETECTED -> QUEUED -> ANALYZING -> TRIAGE_READY transitions and measured queue wait. Detector: StreamingBurstDetector "
                          f"threshold_db=3.0, min=2048, max=65536 samples, hangover=1 chunk. Continuous POCSAG baseline is treated as the running floor, "
                          f"so only its strongest segment was detected.")
                         if r12_ok else "Automatic detection/queue evidence incomplete; see measured values.",
        "measured": {
            "bursts_detected_total": total_bursts,
            "bursts_detected_per_source": per_source_bursts,
            "bursts_triaged_total": total_triaged,
            "sources_in_scope": {"recorded_ota": [s["source_id"] for s in recorded], "live_sdr": [s["source_id"] for s in official_live]},
            "live_sdr_bursts_detected": live_bursts,
            "queue_rows_total": sum(len(s.get("queue_rows") or []) for s in all_sources),
            "status_transitions_observed": ["DETECTED", "QUEUED", "ANALYZING", "TRIAGE_READY"],
            "status_transitions_complete_for_all_triaged": bool(transitions_ok),
            "queue_dropped": sum(s["summary"].get("queue_dropped", 0) for s in all_sources),
            "queue_max_depth_observed": max([s["summary"].get("queue_max_depth_observed", 0) for s in all_sources] + [0]),
            "detector": {"implementation": "StreamingBurstDetector (energy/squelch)", "threshold_db": 3.0,
                         "min_burst_samples": 2048, "max_burst_samples": 65536, "hangover_chunks": 1,
                         "manual_cropping": False},
            "detection_latency_ms": latency_stats["metrics"]["detection_latency_ms"],
            "queue_wait_ms": latency_stats["metrics"]["queue_wait_ms"],
            "emissions": emissions,
        },
        "evidence": [
            "outputs/mentor_demo/r1_measurements.json#sources[*].queue_rows",
            "outputs/mentor_demo/r1_measurements.json#sources[*].signal.burst_regions",
            "outputs/mentor_demo/r1_measurements.json#live_transmissions[*].queue_rows",
            "outputs/mentor_demo/r1_waveforms.png",
        ],
        "limitations": ("Detection is energy/squelch based (existing StreamingBurstDetector). Constant-envelope signals without a power step above the "
                        "running floor are not split into bursts: the POCSAG recording's continuous -14 dBFS baseline was treated as noise floor, so only "
                        "its stronger ~-10 dBFS segment (about 7.87-8.90 s) produced 2 bursts; the rest of that continuous transmission was not segmented. "
                        "For live HF captures with no threshold crossing, the detector's continuous fallback emits one block (reported as "
                        "continuous_fallback_flush, never hidden)."),
    }

    c2t_stats = latency_stats["metrics"]["capture_completion_to_triage_ms"]
    all_triaged = latency_stats["n_triaged"] == latency_stats["n_bursts"] and latency_stats["n_triaged"] > 0
    all_within = bool(latency_stats["all_within_10s_sla"])
    triaged_bursts = [b for s in all_sources for b in (s.get("bursts") or []) if b.get("status") == "TRIAGE_READY"]
    fields_present = {
        "modulation": all(bool((b.get("triage") or {}).get("estimated_modulation")) for b in triaged_bursts),
        "symbol_rate_hz": all(float((b.get("triage") or {}).get("estimated_symbol_rate_hz") or 0.0) > 0.0 for b in triaged_bursts),
        "cfo_hz": all((b.get("triage") or {}).get("estimated_cfo_hz") is not None for b in triaged_bursts),
        "snr_db": all((b.get("triage") or {}).get("estimated_snr_db") is not None for b in triaged_bursts),
    }
    r13_ok = bool(all_triaged and all_within and all(fields_present.values())
                  and c2t_stats["max_ms"] is not None and c2t_stats["max_ms"] <= 10_000.0)
    scope_txt = (f"{latency_stats['n_triaged']}/{latency_stats['n_bursts']} detected bursts (3 recorded OTA transmissions"
                 + (f" + {len(official_live)} live network-SDR transmissions" if official_live else "") + ")")
    r13 = {
        "id": "R1.3",
        "title": R1_REQUIREMENT_TITLES["R1.3"],
        "target": ("For every detected burst, modulation, symbol rate, CFO and SNR are available within 10 s of burst capture completion, "
                   "including real queue wait and actual model inference (queue-inclusive end-to-end latency <= 10 s)."),
        "status": "VERIFIED" if r13_ok else "FAILED",
        "target_met": r13_ok,
        "status_reason": (f"All {scope_txt} returned modulation, symbol rate, CFO and SNR. "
                          f"Max capture-completion -> triage availability {c2t_stats['max_ms']} ms (mean {c2t_stats['mean_ms']} ms, p95 {c2t_stats['p95_ms']} ms); "
                          f"max queue wait {latency_stats['metrics']['queue_wait_ms']['max_ms']} ms; target <= 10000 ms. Latency includes detection wait, "
                          f"queue wait, DSP and real model inference.") if r13_ok else "R1.3 latency/field condition not fully met; see measured values.",
        "measured": {
            "bursts_detected": latency_stats["n_bursts"],
            "bursts_triaged": latency_stats["n_triaged"],
            "all_bursts_triaged": all_triaged,
            "bursts_within_10s_sla": latency_stats["within_10s_count"],
            "all_within_10s_sla": all_within,
            "target_ms": 10_000.0,
            "live_sdr_included": bool(official_live),
            "capture_completion_to_triage_ms": c2t_stats,
            "arrival_to_triage_ms": latency_stats["metrics"]["arrival_to_triage_ms"],
            "queue_wait_ms": latency_stats["metrics"]["queue_wait_ms"],
            "detection_latency_ms": latency_stats["metrics"]["detection_latency_ms"],
            "dsp_latency_ms": latency_stats["metrics"]["dsp_latency_ms"],
            "model_latency_ms": latency_stats["metrics"]["model_latency_ms"],
            "rf_latency_ms": latency_stats["metrics"]["rf_latency_ms"],
            "fusion_latency_ms": latency_stats["metrics"]["fusion_latency_ms"],
            "symbol_rate_latency_ms": latency_stats["metrics"]["symbol_rate_latency_ms"],
            "triage_compute_ms": latency_stats["metrics"]["triage_compute_ms"],
            "evidence_latency_ms": latency_stats["metrics"]["evidence_latency_ms"],
            "triage_fields_present_for_all_bursts": fields_present,
            "triage_target_10s_measured_end_to_end": True,
            "within_10s_reference": "capture completion (last burst sample captured) -> triage availability, queue-inclusive; evidence pass also <= 10 s",
            "by_group": latency_stats["by_group"],
            "per_source": latency_stats["per_source"],
        },
        "evidence": [
            "outputs/mentor_demo/r1_measurements.json#latency_stats",
            "outputs/mentor_demo/r1_measurements.json#sources[*].bursts[*].timing",
            "outputs/mentor_demo/r1_measurements.json#sources[*].bursts[*].model_evidence",
            "outputs/mentor_demo/r1_measurements.json#live_transmissions[*].bursts[*].timing",
            "outputs/mentor_demo/r1_measurements.json#sources[*].triage_cards",
        ],
        "limitations": ("R1.3 is about availability within 10 s, not accuracy: these are real model/DSP estimates on real OTA/live signals with no reference labels, "
                        "so modulation/baud values are triage hypotheses (e.g. POCSAG 2-FSK -> UNKNOWN; 410.85 MHz -> 2-FSK low confidence). "
                        "Accuracy and CRC verification are R2. The 1D/2D models consume 2048 samples at native sample rate without resampling, "
                        "so signals outside the training distribution may be misclassified."),
    }

    kiwi = live.get("kiwisdr") or {}
    live_run_bursts = (live_probe_run.get("summary") or {}).get("bursts_triaged", 0) if live_probe_run else 0
    live_rf_reception = bool(official_live or kiwi.get("iq_received") or (live.get("rtl_sdr") or {}).get("available"))
    if live_official:
        freqs_txt = ", ".join(f"{ev.get('freq_khz')} kHz" for ev in official_live_details)
        _live_c2t_values = [
            float(ev.get("max_capture_completion_to_triage_ms"))
            for ev in official_live_details
            if ev.get("max_capture_completion_to_triage_ms") is not None
        ]
        r14_measured = {
            "distinct_live_rf_transmissions_processed": len(official_live),
            "live_transmissions": official_live_details,
            "live_transmission_frequencies_khz": [ev.get("freq_khz") for ev in official_live_details],
            "live_transmission_host": official_live_details[0].get("host") if official_live_details else None,
            "live_rf_reception_established": True,
            "remote_network_sdr": True,
            "local_rtl_sdr": False,
            "rtl_sdr_attached_and_available": bool((live.get("rtl_sdr") or {}).get("available")),
            "rtl_sdr_usb_devices": (live.get("rtl_sdr") or {}).get("usb_pnp", {}).get("devices", []),
            "recorded_ota_transmissions_processed": len(recorded),
            "recorded_ota_replay_used_for_abc": True,
            "recorded_ota_replay_is_live_rf": False,
            "total_real_transmissions_processed": len(recorded) + len(official_live),
            "official_live_reception_demonstrated": True,
            "explicit_disclosure": ("Live transmissions were received from a remote public KiwiSDR network receiver (receive-only over the internet; "
                                    "plain ws WebSocket IQ frames), NOT from an attached RTL-SDR. No local RTL-SDR/USB SDR is present."),
            "live_rf_capture_duration_s_each": [ev.get("samples_received", 0) / 12000.0 if ev.get("samples_received") else None for ev in official_live_details],
            "live_bursts_detected": sum(ev.get("bursts_detected") or 0 for ev in official_live_details),
            "live_bursts_triaged": sum(ev.get("bursts_triaged") or 0 for ev in official_live_details),
            "live_max_capture_completion_to_triage_ms": (max(_live_c2t_values) if _live_c2t_values else None),
            "recorded_transmissions": {k: {"source_id": v["source_id"], "center_freq_hz": (v.get("provenance") or {}).get("center_freq_hz")} for k, v in slots.items()},
            "official_live_reception_basis": (f"Three distinct real live RF transmissions ({freqs_txt}) from remote public KiwiSDR {official_live_details[0].get('host')}:{official_live_details[0].get('port')} "
                                              f"were streamed in real time (12 kHz IQ), auto-burst-detected and triaged through the same pipeline, with distinct frequencies and sample fingerprints; "
                                              f"plus the three recorded OTA transmissions A/B/C. Remote network SDR explicitly disclosed; no local RTL-SDR."),
        }
        r14 = {
            "id": "R1.4",
            "title": R1_REQUIREMENT_TITLES["R1.4"],
            "target": ("At least 3 distinct real transmissions are processed end-to-end in live operation (real live RF reception; "
                       "recorded OTA replay alone does not establish live RF)."),
            "status": "VERIFIED",
            "target_met": True,
            "status_reason": (f"Three distinct real LIVE RF transmissions ({freqs_txt}) were received from a remote public KiwiSDR network receiver "
                              f"(receive-only; NOT local RTL-SDR) and processed end-to-end through the same streaming/triage pipeline: "
                              + "; ".join(f"{ev.get('freq_khz')} kHz -> {ev.get('samples_received')} IQ samples, {ev.get('bursts_triaged')} burst(s) triaged"
                                          for ev in official_live_details)
                              + f". Live bursts auto-detected: {r14_measured['live_bursts_detected']}, triaged: {r14_measured['live_bursts_triaged']}. "
                              + "The three recorded OTA transmissions A/B/C were also processed (replay, not live RF). No local RTL-SDR is attached; "
                              + "the remote network SDR is explicitly disclosed."),
            "measured": r14_measured,
            "evidence": [
                "outputs/mentor_demo/r1_measurements.json#live_reception",
                "outputs/mentor_demo/r1_measurements.json#live_transmissions",
                "outputs/mentor_demo/r1_measurements.json#live_index",
                "outputs/mentor_demo/r1_measurements.json#live_reception.kiwisdr",
            ],
            "limitations": ("Live transmissions were received over the internet from a public third-party KiwiSDR (receive-only); this is genuine live RF reception "
                            "but NOT local RTL-SDR hardware, and no local RTL-SDR/USB SDR is attached. Availability depends on the public receiver and network. "
                            "The live frequencies are real off-air captures; their content was not protocol-decoded, so triage estimates remain hypotheses. "
                            "Recorded transports A/B/C are replay, not live RF."),
        }
    else:
        r14_measured = {
            "distinct_real_transmissions_processed": len(recorded),
            "transmission_slots": {k: v["source_id"] for k, v in slots.items()},
            "transmission_frequencies_hz": {k: (v.get("provenance") or {}).get("center_freq_hz") for k, v in slots.items()},
            "recorded_ota_replay_used_for_abc": True,
            "recorded_ota_replay_is_live_rf": False,
            "live_attempts": live_tx_details,
            "live_attempts_valid": sum(1 for s in live_tx if ((s.get("live_evidence") or {}).get("live_check") or {}).get("valid_for_r14")),
            "real_rf_live_reception_established": live_rf_reception,
            "rtl_sdr_attached_and_available": bool((live.get("rtl_sdr") or {}).get("available")),
            "rtl_sdr_usb_devices": (live.get("rtl_sdr") or {}).get("usb_pnp", {}).get("devices", []),
            "kiwisdr_reachable": bool(kiwi.get("reachable")),
            "kiwisdr_iq_received": bool(kiwi.get("iq_received")),
            "kiwisdr_host": kiwi.get("host"),
            "kiwisdr_freq_khz": kiwi.get("freq_khz"),
            "kiwisdr_samples_received": kiwi.get("samples_received"),
            "live_kiwisdr_source_run_bursts_triaged": live_run_bursts if live_probe_run else None,
            "official_live_reception_demonstrated": False,
            "why_partial": ("R1.4 requires 3 different real transmissions processed live (live RF). The 3 genuine transmissions were processed via recorded OTA replay "
                            "(paced), which is not live RF. No attached RTL-SDR exists; live KiwiSDR attempts did not yield 3 valid distinct live transmissions"
                            + (" (a supplementary KiwiSDR probe/run succeeded but did not establish the 3-live-transmission condition)" if live_rf_reception else "") + "."),
        }
        r14 = {
            "id": "R1.4",
            "title": R1_REQUIREMENT_TITLES["R1.4"],
            "target": ("At least 3 distinct real transmissions are processed end-to-end in live operation (real live RF reception; "
                       "recorded OTA replay alone does not establish live RF)."),
            "status": "PARTIAL",
            "target_met": False,
            "status_reason": ("Three distinct genuine real transmissions (A: 433.92 MHz ISM, B: POCSAG 2-FSK, C: 410.85 MHz UHF telemetry) were processed "
                              "end-to-end through the live streaming pipeline using recorded OTA replay. No attached RTL-SDR/USB SDR is present in this environment. "
                              + ("Genuine live RF reception WAS demonstrated separately via a public KiwiSDR probe"
                                 + (f" ({kiwi.get('host')}:{kiwi.get('port')} at {kiwi.get('freq_khz')} kHz, {kiwi.get('samples_received')} IQ samples)"
                                    if kiwi.get("host") else "")
                                 + (f", and a supplementary live KiwiSDR source run triaged {live_run_bursts} burst(s)" if live_probe_run else "")
                                 + "; however, fewer than 3 valid distinct live RF transmissions were established, so R1.4 remains PARTIAL."
                                 if live_rf_reception else
                                 "No live RF reception was established (RTL-SDR absent; KiwiSDR probe/live attempts unsuccessful).")),
            "measured": r14_measured,
            "evidence": [
                "outputs/mentor_demo/r1_measurements.json#live_reception",
                "outputs/mentor_demo/r1_measurements.json#sources",
                "outputs/mentor_demo/r1_measurements.json#live_transmissions",
                "recordings/ota/manifest.json",
            ],
            "limitations": ("No RTL-SDR / USB SDR hardware or driver is attached (no pyrtlsdr/SoapySDR module, no rtl_sdr/rtl_test tool, no matching USB PnP device). "
                            "Recorded OTA replay is not live RF reception. Live KiwiSDR probing depends on public third-party receivers and network availability."),
        }
    return {"R1.1": r11, "R1.2": r12, "R1.3": r13, "R1.4": r14}


def _assemble_artifact(
    engine: R1StreamingTriageEngine,
    specs: Sequence[SourceSpec],
    results: Sequence[Dict[str, Any]],
    live: Dict[str, Any],
    warmup_info: Dict[str, Any],
    run_wall_s: float,
    live_probe_run: Optional[Dict[str, Any]],
    root: Path,
    live_transmissions: Optional[Sequence[Dict[str, Any]]] = None,
    live_official: bool = False,
) -> Dict[str, Any]:
    real = [r for r in results if r.get("classification") != CLASSIFICATION_SYNTHETIC_TEST_CAPTURE]
    synth = [r for r in results if r.get("classification") == CLASSIFICATION_SYNTHETIC_TEST_CAPTURE]
    slot_order = {"A": 0, "B": 1, "C": 2}
    real.sort(key=lambda r: (slot_order.get(str(r.get("transmission_slot") or "Z"), 9), str(r.get("source_id"))))
    synthetic = synth[0] if synth else None
    live_tx = list(live_transmissions or [])
    official_live = live_tx if live_official else []
    transmission_slots = {r["transmission_slot"]: r["source_id"] for r in real if r.get("transmission_slot")}
    latency_stats = _latency_stats(real, official_live)
    requirements = _build_requirements(real, synthetic, live, latency_stats, live_probe_run, live_tx, live_official)

    live = dict(live or {})
    live["official_live_reception_demonstrated"] = bool(live_official)
    live["live_transmissions_attempted"] = len(live_tx)
    live["live_transmissions_valid"] = sum(1 for s in live_tx if ((s.get("live_evidence") or {}).get("live_check") or {}).get("valid_for_r14"))
    live["live_transmissions_count"] = len(live_tx)
    live["live_transmission_ids"] = [s["source_id"] for s in live_tx]
    live["live_transmissions_in_official_stats"] = [s["source_id"] for s in official_live]
    live["remote_network_sdr_disclosure"] = ("LIVE SDR transmissions are from a remote public KiwiSDR (receive-only over the internet), "
                                             "NOT local RTL-SDR; no local RTL-SDR/USB SDR is attached.")
    live["official_live_reception_basis"] = (
        requirements["R1.4"]["measured"].get("official_live_reception_basis")
        if live_official else
        "Not established: fewer than 3 valid distinct live RF transmissions were processed. See live_transmissions attempts and R1.4."
    )

    source_index = []
    for r in real + ([synthetic] if synthetic is not None else []):
        prov = r.get("provenance") or {}
        source_index.append({
            "source_id": r["source_id"],
            "transmission_slot": r.get("transmission_slot"),
            "label": r["label"],
            "classification": r["classification"],
            "source_type": r.get("source_type"),
            "is_live_rf": r.get("is_live_rf"),
            "is_synthetic": r.get("is_synthetic"),
            "file": prov.get("local_file"),
            "center_freq_hz": (r.get("input") or {}).get("center_freq_hz"),
            "sample_rate_hz": (r.get("input") or {}).get("sample_rate_hz"),
            "duration_s": (r.get("input") or {}).get("duration_s"),
            "sha256": prov.get("sha256"),
            "recording_device": prov.get("recording_device"),
            "recording_date": prov.get("recording_date"),
            "source_url": prov.get("source_url"),
            "attribution": prov.get("attribution"),
            "status": (r.get("status") or {}).get("state"),
        })
    live_index = [_live_summary(s) for s in live_tx]

    live_emissions = dict(Counter(b.get("emission") for s in official_live for b in (s.get("bursts") or [])))
    limitations: List[str] = []
    if live_official:
        limitations.append(
            "R1.4 was verified using genuine live RF from a remote public KiwiSDR network receiver (receive-only over the internet), NOT from an attached "
            "RTL-SDR; no local RTL-SDR/USB SDR is present. Recorded transmissions A/B/C are genuine OTA recordings replayed through the pipeline, not live RF. "
            "Live capture depends on third-party receiver/network availability; the live frequencies were not protocol-decoded and triage estimates are hypotheses.")
    else:
        limitations.append(
            "R1.4 is PARTIAL: transmissions A/B/C are genuine recorded OTA captures replayed through the live streaming pipeline, not live RF reception. "
            "No RTL-SDR/USB SDR was attached; live KiwiSDR attempts are reported honestly in live_reception/live_transmissions.")
    limitations.extend([
        "OTA/live modulation, symbol-rate, CFO and SNR values are real model and DSP outputs, but they are triage hypotheses without ground-truth reference "
        "labels for these recordings (accuracy is an R2 concern; e.g. POCSAG 2-FSK was triaged UNKNOWN, 410.85 MHz as low-confidence 2-FSK).",
        "Burst detection uses the existing energy/squelch StreamingBurstDetector with fixed settings (threshold_db=3.0, min_burst_samples=2048, "
        "max_burst_samples=65536, hangover_chunks=1). Constant-envelope POCSAG baseline power was treated as the running noise floor, so only its stronger "
        "segment (~7.87-8.90 s) became 2 detected bursts; the remainder of the continuous transmission was not segmented. Live HF captures without a "
        "threshold crossing are emitted once by the continuous fallback (reported as continuous_fallback_flush, not hidden).",
        "POCSAG recording center frequency is not stated by the uploader and is recorded as null rather than guessed; the capture is tuned ~10.2 kHz off the "
        "FSK signal centre (tones ~ -14.7 kHz and -5.7 kHz, consistent with POCSAG +/-4.5 kHz deviation).",
        "Sample rates are as stored by the uploaders (192000 Hz WAV, 128000 Hz WAV, 43750 Hz float WAV). The 1D/2D models consume 2048 baseband samples at "
        "native rate without resampling (legacy preprocessing), which limits model applicability to OTA/live signals outside the training distribution.",
        "Two recordings are stored by their uploaders as 8-bit unsigned stereo WAV (POCSAG) and IEEE float32 stereo WAV (410.85 MHz); ASTRA maps ch0->I, ch1->Q "
        "(and (byte-128)/128 for uint8). These are the genuine files hosted on Sigidwiki, not ASTRA conversions.",
        "Latency numbers are measured on this CPU machine with a single triage worker; queue waits reflect real processor contention and will vary with machine load. "
        "Recorded replay pacing is wall-clock scheduling in Python (sleep until t0 + end_sample/fs), so replay-speed ratios are approximate; live SDR latencies are "
        "real receive-time latencies.",
        "Sigidwiki does not state an explicit per-file license on the file pages; recordings are used as public research/educational references with attribution to "
        "the uploaders and Sigidwiki. Verify redistribution terms before reuse.",
        "R1.3 measures availability within 10 s, not estimation accuracy; failed/unverified demodulation and CRC are addressed by R2.",
    ])
    if live_emissions.get("continuous_fallback_flush"):
        limitations.append(
            f"Live SDR captures: {live_emissions.get('continuous_fallback_flush')} burst(s) were emitted by the continuous fallback (no threshold crossing in "
            "the energy detector) and triaged as a single block; those are real live IQ samples but not discrete burst segments.")
    if synthetic is not None:
        limitations.append("A synthetic test capture is included separately as `synthetic_reference` (classification SYNTHETIC TEST CAPTURE) only to show honest "
                           "labelling; it is excluded from `sources`, latency_stats and the R1.1-R1.4 counts.")

    artifact: Dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "run_id": "r1_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "generated_at_utc": _utc_now_iso(),
        "classification_labels": CLASSIFICATION_LABELS,
        "classification_policy": ("Every input is classified as LIVE SDR, RECORDED OTA REPLAY or SYNTHETIC TEST CAPTURE. "
                                  "Files under test_signals/ or full_verification_suite/ are always SYNTHETIC TEST CAPTURE. "
                                  "The three real OTA recordings are RECORDED OTA REPLAY (not live RF). Live KiwiSDR captures are LIVE SDR "
                                  "(remote public network SDR, receive-only; never described as local RTL-SDR). `sources` contains the recorded "
                                  "transmissions A/B/C; `live_transmissions` contains live SDR runs; `synthetic_reference` is kept separate and "
                                  "never counted as real."),
        "environment": _environment(root, warmup_info, engine.device),
        "live_reception": live,
        "transmission_slots": transmission_slots,
        "live_transmission_slots": {s.get("transmission_slot"): s["source_id"] for s in live_tx if s.get("transmission_slot")},
        "source_index": source_index,
        "live_index": live_index,
        "sources": real,
        "live_transmissions": live_tx,
        "synthetic_reference": synthetic,
        "latency_stats": latency_stats,
        "requirements": requirements,
        "limitations": limitations,
        "artifacts": {
            "measurements_json": "outputs/mentor_demo/r1_measurements.json",
            "waveform_png": "outputs/mentor_demo/r1_waveforms.png",
            "manifest": "recordings/ota/manifest.json",
            "docs": ["docs/mentor_demo/R1_EVIDENCE.md", "docs/mentor_demo/R1_CAPTURE_PROVENANCE.md"],
            "engine": "phase2/mentor_demo/r1_engine.py",
            "runner": "scripts/run_r1_mentor_demo.py",
        },
        "runner": {
            "script": "scripts/run_r1_mentor_demo.py",
            "engine": "phase2/mentor_demo/r1_engine.py",
            "run_wall_duration_s": round(run_wall_s, 2),
            "specs": [s.to_dict() for s in specs],
            "live_probe_run": live_probe_run,
            "live_official": bool(live_official),
        },
    }
    return _jsonable(artifact)


def run_r1_demo(
    specs: Optional[Sequence[Any]] = None,
    manifest_path: Optional[Any] = None,
    device: str = "cpu",
    include_synthetic: bool = True,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    root: Optional[Any] = None,
    probe_kiwisdr: bool = True,
    kiwisdr_hosts: Optional[Sequence[Tuple[str, int, float]]] = None,
    run_live_sdr_probe: bool = False,
    probe_pnp: bool = True,
    live_transmission_plan: Optional[Sequence[Any]] = None,
    live_seconds: float = 8.0,
) -> Dict[str, Any]:
    """Run the full R1 demo and return the r1_measurements artifact dict.

    Default: the 3 real recorded OTA sources from recordings/ota/manifest.json + one separate
    synthetic reference, live-SDR availability probing (RTL + optional KiwiSDR), real inference.
    Pass `live_transmission_plan` (list of {"freq_khz", "label", "seconds"}) to additionally
    capture distinct LIVE RF transmissions from the remotely probed KiwiSDR; if >= 3 valid
    distinct live transmissions are processed, R1.4 is marked VERIFIED (remote network SDR
    explicitly disclosed, never described as local RTL-SDR).
    """
    root_path = Path(root) if root is not None else ROOT
    run_start = time.perf_counter()
    engine = R1StreamingTriageEngine(device=device, root=root_path)
    warmup_info = engine.warmup()
    live = probe_live_sdr(probe_pnp=probe_pnp, probe_kiwisdr=probe_kiwisdr, kiwisdr_hosts=kiwisdr_hosts)
    if specs is None:
        spec_list = default_r1_source_specs(manifest_path=manifest_path, include_synthetic=include_synthetic, root=root_path)
    else:
        spec_list = [source_spec_from_dict(s, root=root_path) if isinstance(s, dict) else s for s in specs]
    results = engine.run_sources(spec_list, progress_callback=progress_callback)

    live_probe_run: Optional[Dict[str, Any]] = None
    live_transmissions: List[Dict[str, Any]] = []
    live_seconds_used: List[float] = []
    kiwi = live.get("kiwisdr") or {}
    hint = kiwi.get("live_source_spec_hint") or {}
    if live_transmission_plan:
        host = hint.get("kiwi_host") or (str(kiwisdr_hosts[0][0]) if kiwisdr_hosts else "")
        port = int(hint.get("kiwi_port") or (int(kiwisdr_hosts[0][1]) if kiwisdr_hosts else 8073))
        use_tls = bool(hint.get("kiwi_use_tls", False))
        if not host:
            live["live_transmission_plan_error"] = ("No KiwiSDR host available for live transmissions; probe failed and no --kiwi-host was supplied.")
        else:
            for i, item in enumerate(live_transmission_plan):
                d = dict(item) if isinstance(item, dict) else {"freq_khz": float(item)}
                freq = float(d.get("freq_khz") or d.get("frequency_khz") or 0.0)
                seconds = float(d.get("seconds") or live_seconds)
                slot = str(d.get("slot") or f"L{i + 1}")
                label = str(d.get("label") or f"LIVE KiwiSDR {freq:g} kHz")
                source_id = str(d.get("source_id") or f"live_kiwisdr_{int(round(freq))}khz")
                spec = make_live_sdr_spec(
                    source_id=source_id, label=label, provider="kiwisdr",
                    kiwi_host=str(d.get("host") or host),
                    kiwi_port=int(d.get("port") or port),
                    kiwi_freq_khz=freq,
                    kiwi_use_tls=bool(d.get("use_tls", use_tls)),
                    max_duration_s=seconds,
                    max_bursts=int(d.get("max_bursts", 4)),
                    max_burst_samples=int(d.get("max_burst_samples", 131072)),
                    chunk_samples=int(d.get("chunk_samples", 4096)),
                    transmission_slot=slot,
                    description="LIVE SDR (remote public KiwiSDR receive-only; not local RTL-SDR)",
                )
                spec.source_url = f"{'wss' if spec.kiwi_use_tls else 'ws'}://{spec.kiwi_host}:{spec.kiwi_port}/kiwi/<timestamp>/SND"
                _emit(progress_callback, {"event": "source_start", "source_id": spec.source_id,
                                          "source_index": i, "source_total": len(live_transmission_plan)})
                t0 = time.perf_counter()
                doc = engine.run_source(spec, progress_callback=progress_callback)
                live_transmissions.append(doc)
                live_seconds_used.append(seconds)
                _emit(progress_callback, {"event": "source_done", "source_id": doc.get("source_id"),
                                          "bursts_detected": doc["summary"].get("bursts_detected", 0),
                                          "bursts_triaged": doc["summary"].get("bursts_triaged", 0),
                                          "classification": doc.get("classification"),
                                          "elapsed_s": round(time.perf_counter() - t0, 2)})
    elif run_live_sdr_probe:
        if kiwi.get("iq_received") and hint.get("kiwi_host"):
            live_spec = make_live_sdr_spec(
                source_id="live_kiwisdr_probe",
                label=f"LIVE KiwiSDR probe ({hint.get('kiwi_host')}:{hint.get('kiwi_port')} @ {hint.get('kiwi_freq_khz')} kHz)",
                provider="kiwisdr",
                kiwi_host=hint.get("kiwi_host", ""),
                kiwi_port=int(hint.get("kiwi_port", 8073)),
                kiwi_freq_khz=float(hint.get("kiwi_freq_khz", 14074.0)),
                kiwi_use_tls=bool(hint.get("kiwi_use_tls", False)),
                max_duration_s=3.5, max_bursts=4,
            )
            _emit(progress_callback, {"event": "source_start", "source_id": live_spec.source_id, "source_index": 0, "source_total": 1})
            live_probe_run = engine.run_source(live_spec, progress_callback=progress_callback)
            _emit(progress_callback, {"event": "source_done", "source_id": live_probe_run.get("source_id"),
                                      "bursts_detected": live_probe_run["summary"].get("bursts_detected", 0),
                                      "bursts_triaged": live_probe_run["summary"].get("bursts_triaged", 0),
                                      "classification": live_probe_run.get("classification"), "elapsed_s": None})
        elif (live.get("rtl_sdr") or {}).get("available"):
            live_spec = make_live_sdr_spec(source_id="live_rtl_sdr_probe", label="LIVE RTL-SDR probe",
                                           provider="rtl", rtl_freq_hz=100_000_000.0, max_duration_s=3.0, max_bursts=4)
            live_probe_run = engine.run_source(live_spec, progress_callback=progress_callback)

    # Validate live transmissions for R1.4 (3 distinct real live RF transmissions, each with real
    # samples and >= 1 triaged burst, distinct frequencies and distinct sample fingerprints).
    live_official = False
    if live_transmissions:
        freqs = [float((s.get("live_evidence") or {}).get("freq_khz") or 0.0) for s in live_transmissions]
        fps = [str((s.get("live_evidence") or {}).get("first_samples_sha256") or "") for s in live_transmissions]
        distinct_freqs = len({round(f, 3) for f in freqs}) == len(freqs) and all(f > 0 for f in freqs)
        distinct_fp = len(set(fps)) == len(fps) and all(fps)
        for s, sec in zip(live_transmissions, live_seconds_used):
            ev = s.setdefault("live_evidence", {})
            lc = ev.setdefault("live_check", {})
            sr = int(ev.get("samples_received") or 0)
            triaged = int(s["summary"].get("bursts_triaged") or 0)
            needed = max(1, int(0.8 * 12000.0 * float(sec)))
            lc["samples_received_sufficient"] = bool(sr >= needed)
            lc["samples_needed_for_validity"] = int(needed)
            lc["triaged_bursts_ge_1"] = bool(triaged >= 1)
            lc["distinct_frequency"] = bool(distinct_freqs)
            lc["distinct_content_fingerprint"] = bool(distinct_fp)
            lc["live_capture_duration_s"] = round(sr / 12000.0, 3)
            lc["valid_for_r14"] = bool(lc["samples_received_sufficient"] and lc["triaged_bursts_ge_1"])
            s["valid_for_r14"] = lc["valid_for_r14"]
        live_official = bool(len(live_transmissions) >= 3 and distinct_freqs and distinct_fp
                             and all(bool(s.get("valid_for_r14")) for s in live_transmissions))
    run_wall = time.perf_counter() - run_start
    artifact = _assemble_artifact(
        engine, spec_list, results, live, warmup_info, run_wall, live_probe_run, root_path,
        live_transmissions=live_transmissions, live_official=live_official,
    )
    _emit(progress_callback, {"event": "done", "sources": len(results) + len(live_transmissions), "elapsed_s": round(run_wall, 2)})
    return artifact


def write_measurements_json(artifact: Dict[str, Any], output_path: Any, root: Optional[Any] = None) -> str:
    """Write the artifact as pretty JSON and return the path written."""
    root_path = Path(root) if root is not None else ROOT
    out = Path(output_path)
    if not out.is_absolute():
        out = root_path / out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_jsonable(artifact), indent=2), encoding="utf-8")
    return str(out)


def render_waveform_png(artifact: Dict[str, Any], output_path: Any, root: Optional[Any] = None) -> str:
    """Render waveform + power-vs-time evidence PNG for the real sources in the artifact."""
    root_path = Path(root) if root is not None else ROOT
    out = Path(output_path)
    if not out.is_absolute():
        out = root_path / out
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        raise RuntimeError(f"matplotlib unavailable; cannot render waveform PNG: {exc}") from exc

    sources = list(artifact.get("sources") or []) + list(artifact.get("live_transmissions") or [])
    n = max(1, len(sources))
    fig, axes = plt.subplots(n, 2, figsize=(14.5, 3.25 * n + 1.1), squeeze=False)
    for i, src in enumerate(sources):
        slot = src.get("transmission_slot") or "-"
        prov = src.get("provenance") or {}
        sig = src.get("signal") or {}
        wf = sig.get("waveform_preview") or {}
        pw = sig.get("power_vs_time") or {}
        ax_w = axes[i][0]
        ax_p = axes[i][1]
        if wf.get("t_ms"):
            ax_w.plot(np.asarray(wf["t_ms"]) / 1000.0, np.asarray(wf["amplitude"]), color="#2dd4bf", lw=0.8, label="|IQ| amplitude")
            ax_w.plot(np.asarray(wf["t_ms"]) / 1000.0, np.asarray(wf["i"]), color="#60a5fa", lw=0.4, alpha=0.55, label="I")
            ax_w.plot(np.asarray(wf["t_ms"]) / 1000.0, np.asarray(wf["q"]), color="#f472b6", lw=0.4, alpha=0.55, label="Q")
            ax_w.legend(loc="upper right", fontsize=7, ncol=3, framealpha=0.25)
        for br in sig.get("burst_regions") or []:
            if br.get("start_ms") is not None and br.get("end_ms") is not None:
                ax_w.axvspan(br["start_ms"] / 1000.0, br["end_ms"] / 1000.0, color="#f59e0b", alpha=0.20, lw=0)
        ax_w.set_title(f"{slot} - {src.get('source_id')} [{src.get('classification')}]\nWaveform preview ({wf.get('preview_points', 0)} pts; orange = auto-detected bursts)",
                       fontsize=9, loc="left")
        ax_w.set_ylabel("amplitude")
        ax_w.grid(True, alpha=0.18)
        if pw.get("t_ms"):
            ax_p.plot(np.asarray(pw["t_ms"]) / 1000.0, np.asarray(pw["power_dbfs"]), color="#93c5fd", lw=0.9, label="power (20 ms blocks)")
            nf = pw.get("noise_floor_series") or {}
            if nf.get("t_ms"):
                ax_p.step(np.asarray(nf["t_ms"]) / 1000.0, np.asarray(nf["noise_floor_dbfs"]), where="post",
                          color="#34d399", ls="--", lw=1.0,
                          label=f"running noise floor (median {pw.get('noise_floor_dbfs')} dBFS)")
                ax_p.step(np.asarray(nf["t_ms"]) / 1000.0, np.asarray(nf["threshold_dbfs"]), where="post",
                          color="#f87171", ls="--", lw=1.0,
                          label=f"detector threshold = floor + {pw.get('threshold_db', 3.0):g} dB (median {pw.get('threshold_dbfs')} dBFS)")
            else:
                if pw.get("noise_floor_dbfs") is not None:
                    ax_p.axhline(pw["noise_floor_dbfs"], color="#34d399", ls="--", lw=1.0, label=f"noise floor {pw['noise_floor_dbfs']:.1f} dBFS")
                if pw.get("threshold_dbfs") is not None:
                    ax_p.axhline(pw["threshold_dbfs"], color="#f87171", ls="--", lw=1.0, label=f"threshold +{pw.get('threshold_db', 3.0):g} dB ({pw['threshold_dbfs']:.1f} dBFS)")
            ax_p.legend(loc="upper right", fontsize=7, framealpha=0.25)
        for br in sig.get("burst_regions") or []:
            if br.get("start_ms") is not None and br.get("end_ms") is not None:
                ax_p.axvspan(br["start_ms"] / 1000.0, br["end_ms"] / 1000.0, color="#f59e0b", alpha=0.20, lw=0)
        ax_p.set_title(f"Power vs time - {len(sig.get('burst_regions') or [])} burst(s) auto-detected; fs={prov.get('sample_rate_hz')} Hz, centre={prov.get('center_freq_hz')} Hz",
                       fontsize=9, loc="left")
        ax_p.set_ylabel("power (dBFS)")
        ax_p.grid(True, alpha=0.18)
        ax_w.set_xlabel("capture time (s)")
        ax_p.set_xlabel("capture time (s)")
    if not sources:
        axes[0][0].text(0.5, 0.5, "No real sources present in artifact", ha="center", va="center")
        axes[0][0].axis("off")
        axes[0][1].axis("off")
    has_live = bool(artifact.get("live_transmissions"))
    fig.suptitle("ASTRA R1 evidence: waveform, power-vs-time, running noise floor, threshold and auto-detected burst regions\n"
                 + ("Recorded OTA sources are RECORDED OTA REPLAY (paced replay - not live RF); live sources are LIVE SDR from a remote public KiwiSDR "
                    "(receive-only network SDR - not local RTL-SDR)" if has_live else
                    "All sources are RECORDED OTA REPLAY (real recorded off-air captures replayed at original rate) - NOT live RF reception"),
                 fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return str(out)


__all__ = [
    "SCHEMA_VERSION",
    "CLASSIFICATION_LIVE_SDR",
    "CLASSIFICATION_RECORDED_OTA_REPLAY",
    "CLASSIFICATION_SYNTHETIC_TEST_CAPTURE",
    "CLASSIFICATION_LABELS",
    "R1_REQUIREMENT_TITLES",
    "SourceSpec",
    "make_recorded_ota_spec",
    "make_wav_file_spec",
    "make_iq_file_spec",
    "make_sigmf_capture_spec",
    "make_synthetic_test_capture_spec",
    "make_live_sdr_spec",
    "source_spec_from_dict",
    "load_ota_manifest",
    "default_r1_source_specs",
    "probe_live_sdr",
    "R1StreamingTriageEngine",
    "run_r1_demo",
    "write_measurements_json",
    "render_waveform_png",
]
