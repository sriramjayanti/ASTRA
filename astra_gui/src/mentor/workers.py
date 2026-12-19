"""Background QThread workers for actual R1 replay and R2 benchmark execution.

Heavy ML imports (torch / xgboost / sklearn / phase2 modules) happen only inside
``run()`` on the worker thread.  Importing this module (and showing the
workspace) never loads model weights, so the workbook appears promptly and the
UI stays responsive with real RUNNING / NOT TESTED states.
"""

from __future__ import annotations

import inspect
import os
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional

from PySide6.QtCore import QThread, Signal

from .loaders import (
    R1_MODULE_RELPATH,
    R2_MODULE_RELPATH,
)


class _Cancelled(Exception):
    """Internal cooperative-cancel signal raised from progress callbacks."""


def _import_r1_engine():
    from phase2.mentor_demo import r1_engine  # lazy: loads torch only in worker thread
    return r1_engine


def _import_r2_benchmark():
    from phase2.mentor_demo import r2_benchmark  # lazy
    return r2_benchmark


# ---------------------------------------------------------------------------
# R1 engine cache: model initialization happens once and is reused by every
# Replay / Analyze click (Transmission A/B/C and capture replay alike).
# ---------------------------------------------------------------------------

_R1_ENGINE: Any = None
_R1_ENGINE_DEVICE: str = ""
_R1_WARMED: bool = False
_R1_ENGINE_LOCK = threading.Lock()
_R1_WARMUP_LOCK = threading.Lock()


def _preferred_device() -> str:
    """Prefers CUDA when actually available; honours ASTRA_DEVICE override."""
    override = os.environ.get("ASTRA_DEVICE") or os.environ.get("ASTRA_R1_DEVICE")
    if override:
        return override
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def _get_r1_engine() -> Any:
    """Returns the process-wide cached R1 triage engine (created once, lazily)."""
    global _R1_ENGINE, _R1_ENGINE_DEVICE
    if _R1_ENGINE is not None:
        return _R1_ENGINE
    with _R1_ENGINE_LOCK:
        if _R1_ENGINE is None:
            eng = _import_r1_engine()
            device = _preferred_device()
            _R1_ENGINE = eng.R1StreamingTriageEngine(device=device, top_k=3)
            _R1_ENGINE_DEVICE = device
    return _R1_ENGINE


def _warm_r1_engine(engine: Any) -> bool:
    """Warms the cached engine once. Returns True only when this call warmed it."""
    global _R1_WARMED, _R1_ENGINE, _R1_ENGINE_DEVICE
    if _R1_WARMED:
        return False
    with _R1_WARMUP_LOCK:
        if _R1_WARMED:
            return False
        warmup = getattr(engine, "warmup", None)
        if not callable(warmup):
            _R1_WARMED = True
            return False
        try:
            warmup()
        except Exception:
            # If CUDA was selected but unavailable/broken, fall back to CPU once.
            if _R1_ENGINE_DEVICE != "cpu":
                eng = _import_r1_engine()
                _R1_ENGINE = eng.R1StreamingTriageEngine(device="cpu", top_k=3)
                _R1_ENGINE_DEVICE = "cpu"
                _R1_ENGINE.warmup()
                engine = _R1_ENGINE
            else:
                raise
        _R1_WARMED = True
    return True


def reset_r1_engine_cache() -> None:
    """Test/helper hook: forget the cached engine (not used during normal operation)."""
    global _R1_ENGINE, _R1_ENGINE_DEVICE, _R1_WARMED
    with _R1_ENGINE_LOCK:
        _R1_ENGINE = None
        _R1_ENGINE_DEVICE = ""
        _R1_WARMED = False


def _spec_attr(spec: Any, name: str, default: Any = None) -> Any:
    if isinstance(spec, dict):
        return spec.get(name, default)
    return getattr(spec, name, default)


def _spec_matches(spec: Any, request: Dict[str, Any]) -> bool:
    sid = str(request.get("source_id") or "")
    path = request.get("path")
    category = str(request.get("category") or "").upper()
    kind = str(_spec_attr(spec, "kind", "") or "").lower()
    classification = str(_spec_attr(spec, "classification", "") or "").upper()
    spec_sid = str(_spec_attr(spec, "source_id", "") or "")
    spec_path = _spec_attr(spec, "path", None)
    if sid and spec_sid and sid == spec_sid:
        return True
    if path and spec_path:
        try:
            if Path(path).resolve() == Path(spec_path).resolve():
                return True
        except Exception:
            if str(path) == str(spec_path):
                return True
    if "SYNTH" in category:
        return ("SYNTH" in classification) or kind == "synthetic_test_capture"
    if "LIVE" in category:
        return kind == "live_sdr" or classification == "LIVE SDR"
    if "OTA" in category or "RECORD" in category:
        if "RECORDED OTA" in classification:
            return True
    return False


def _call_factory(factory: Any, kwargs: Dict[str, Any]) -> Any:
    """Calls an engine factory with only the keyword arguments it accepts."""
    try:
        sig = inspect.signature(factory)
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if accepts_var_kw:
            return factory(**kwargs)
        accepted = {k: v for k, v in kwargs.items() if k in sig.parameters}
        # Positional-only first parameter (e.g. path) is passed through if named
        return factory(**accepted)
    except (TypeError, ValueError):
        return factory(**kwargs)


def _build_direct_spec(eng: Any, request: Dict[str, Any], kind: str, classification: str) -> Any:
    """Constructs SourceSpec directly when no factory matches (defensive fallback)."""
    SourceSpec = getattr(eng, "SourceSpec", None)
    if SourceSpec is None:
        raise RuntimeError(
            "R1 engine does not expose SourceSpec or matching factories; cannot build a source specification."
        )
    path = request.get("path")
    meta = request.get("metadata") or {}
    provenance = request.get("provenance") or {}
    fallback_id = request.get("source_id") or (Path(str(path)).stem if path else kind)
    values = {
        "source_id": str(fallback_id),
        "label": str(request.get("label") or fallback_id),
        "kind": kind,
        "classification": classification,
        "path": Path(path) if path else None,
        "center_freq_hz": _pick_float(meta, provenance, keys=("center_freq_hz", "center_frequency_hz", "center_freq")),
        "sample_rate_hz": _pick_float(meta, provenance, keys=("sample_rate_hz", "sample_rate", "fs")),
        "source_url": provenance.get("source_url") or meta.get("source_url"),
        "source_page_url": provenance.get("source_page_url") or meta.get("source_page_url"),
        "recording_device": provenance.get("recording_device") or meta.get("recording_device"),
        "recording_date": provenance.get("recording_date") or meta.get("recording_date"),
        "license": provenance.get("license") or meta.get("license"),
        "attribution": provenance.get("attribution") or meta.get("attribution"),
        "notes": request.get("notes"),
    }
    try:
        fields = {f.name for f in _dataclass_fields(SourceSpec)}
    except Exception:
        fields = set(values.keys())
    kwargs = {k: v for k, v in values.items() if k in fields and v is not None}
    if "source_id" in fields and "source_id" not in kwargs:
        kwargs["source_id"] = values["source_id"]
    if "kind" in fields:
        kwargs["kind"] = kind
    if "classification" in fields:
        kwargs["classification"] = classification
    if "path" in fields:
        kwargs["path"] = values["path"]
    return SourceSpec(**kwargs)


def _dataclass_fields(cls: Any):
    import dataclasses

    return dataclasses.fields(cls)


def _pick_float(a: Dict[str, Any], b: Dict[str, Any], keys: tuple) -> Optional[float]:
    for src in (a, b):
        if not isinstance(src, dict):
            continue
        for k in keys:
            if src.get(k) is not None:
                try:
                    return float(src[k])
                except (TypeError, ValueError):
                    pass
    return None


def build_r1_source_spec(eng: Any, request: Dict[str, Any]) -> Any:
    """Resolves a UI capture request to a real r1_engine SourceSpec.

    Preference order:
      1. A spec returned by ``default_r1_source_specs`` matching the request
         (source_id / path / category). This keeps the engine's official
         provenance metadata attached to the three recorded OTA sources.
      2. The engine's category-specific factory (live SDR, synthetic, WAV, IQ,
         SigMF, recorded OTA).
      3. Direct SourceSpec construction as a defensive fallback.
    """
    category = str(request.get("category") or "").upper()
    path = request.get("path")
    source_id = str(request.get("source_id") or "")
    metadata = request.get("metadata") or {}
    provenance = request.get("provenance") or {}

    default_specs: List[Any] = []
    fn = getattr(eng, "default_r1_source_specs", None)
    if callable(fn):
        try:
            default_specs = list(fn(include_synthetic=True) or [])
        except TypeError:
            try:
                default_specs = list(fn() or [])
            except Exception:
                default_specs = []
        except Exception:
            default_specs = []
    # 1) match official defaults
    for spec in default_specs:
        if _spec_matches(spec, request):
            return spec
    if "SYNTH" in category:
        for spec in default_specs:
            if str(_spec_attr(spec, "classification", "")).upper() == "SYNTHETIC TEST CAPTURE" or str(_spec_attr(spec, "kind", "")) == "synthetic_test_capture":
                return spec
    if "LIVE" in category:
        for spec in default_specs:
            if str(_spec_attr(spec, "kind", "")) == "live_sdr":
                return spec

    suffix = Path(str(path)).suffix.lower() if path else ""
    if "LIVE" in category:
        kind, classification = "live_sdr", "LIVE SDR"
    elif "SYNTH" in category:
        kind, classification = "synthetic_test_capture", "SYNTHETIC TEST CAPTURE"
    elif "SIGMF" in category or suffix.startswith(".sigmf"):
        kind, classification = "sigmf_capture", "RECORDED OTA REPLAY"
    elif "WAV" in category or suffix == ".wav":
        kind, classification = ("recorded_ota_replay" if ("OTA" in category or "RECORD" in category) else "wav_file"), "RECORDED OTA REPLAY"
    elif "OTA" in category or "RECORD" in category:
        kind = "recorded_ota_replay"
        classification = "RECORDED OTA REPLAY"
    else:
        kind, classification = "iq_file", "RECORDED OTA REPLAY" if request.get("is_real_ota") else category or "IQ FILE"

    # 2) factories
    factory_names = {
        "live_sdr": ("make_live_sdr_spec",),
        "synthetic_test_capture": ("make_synthetic_test_capture_spec",),
        "sigmf_capture": ("make_sigmf_capture_spec",),
        "wav_file": ("make_wav_file_spec",),
        "iq_file": ("make_iq_file_spec",),
        "recorded_ota_replay": ("make_recorded_ota_spec", "make_wav_file_spec", "make_sigmf_capture_spec", "make_iq_file_spec"),
    }.get(kind, ("make_iq_file_spec",))
    if "SYNTH" in category:
        factory_names = ("make_synthetic_test_capture_spec",)
    if "LIVE" in category:
        factory_names = ("make_live_sdr_spec",)

    kwargs: Dict[str, Any] = {
        "source_id": source_id or (Path(str(path)).stem if path else kind),
        "label": request.get("label") or source_id or kind,
        "path": Path(path) if path else None,
        "center_freq_hz": _pick_float(metadata, provenance, ("center_freq_hz", "center_frequency_hz", "center_freq")),
        "sample_rate_hz": _pick_float(metadata, provenance, ("sample_rate_hz", "sample_rate", "fs")),
        "source_url": provenance.get("source_url") or metadata.get("source_url"),
        "source_page_url": provenance.get("source_page_url") or metadata.get("source_page_url"),
        "recording_device": provenance.get("recording_device") or metadata.get("recording_device"),
        "recording_date": provenance.get("recording_date") or metadata.get("recording_date"),
        "license": provenance.get("license") or metadata.get("license"),
        "attribution": provenance.get("attribution") or metadata.get("attribution"),
        "notes": request.get("notes"),
        "classification": classification,
        "kind": kind,
        # Live SDR capture parameters (used when replaying a specific live RF band
        # from the R1 evidence; ignored by file/OTA factories).
        "provider": request.get("provider") or "kiwisdr",
        "kiwi_host": request.get("kiwi_host") or provenance.get("kiwi_host") or metadata.get("kiwi_host"),
        "kiwi_port": request.get("kiwi_port") or provenance.get("kiwi_port") or metadata.get("kiwi_port"),
        "kiwi_freq_khz": request.get("kiwi_freq_khz") or provenance.get("kiwi_freq_khz") or metadata.get("kiwi_freq_khz"),
        "kiwi_use_tls": request.get("kiwi_use_tls"),
    }
    for fname in factory_names:
        factory = getattr(eng, fname, None)
        if not callable(factory):
            continue
        try:
            return _call_factory(factory, {k: v for k, v in kwargs.items() if v is not None})
        except TypeError:
            # Try without optional metadata
            try:
                minimal = {k: kwargs[k] for k in ("source_id", "label", "path", "center_freq_hz", "sample_rate_hz") if kwargs.get(k) is not None}
                return _call_factory(factory, minimal)
            except TypeError:
                try:
                    if kwargs.get("path") is not None:
                        return factory(kwargs["path"])
                except Exception:
                    pass
            except Exception:
                pass
        except Exception:
            continue
    # 3) direct construction
    return _build_direct_spec(eng, request, kind, classification)


# ---------------------------------------------------------------------------
# R1 replay worker
# ---------------------------------------------------------------------------

class R1ReplayWorker(QThread):
    """Runs one R1 capture/replay through the real streaming triage engine."""

    progress = Signal(dict)
    finished_ok = Signal(dict)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, request: Dict[str, Any], parent: Optional[Any] = None):
        super().__init__(parent)
        self.request = dict(request or {})
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:  # noqa: D401
        request = self.request
        try:
            eng = _import_r1_engine()
        except Exception as exc:
            self.failed.emit(
                f"R1 engine is not available ({R1_MODULE_RELPATH}): {type(exc).__name__}: {exc}\n"
                "The R1 tab will show honest NOT TESTED states until the engine is present."
            )
            return
        try:
            engine = _get_r1_engine()
            device = _R1_ENGINE_DEVICE or "cpu"
            cached = _R1_WARMED
            self.progress.emit({
                "event": "phase", "phase": "prepare",
                "message": f"Building source specification for {request.get('label') or request.get('source_id') or 'capture'}…"
                + (f" (reusing cached engine on {device})" if cached else f" (engine device: {device})"),
            })
            spec = build_r1_source_spec(eng, request)
            kind = str(_spec_attr(spec, "kind", ""))
            if callable(getattr(engine, "probe_live_sdr", None)) and kind == "live_sdr":
                try:
                    probe = engine.probe_live_sdr()
                    self.progress.emit({"event": "live_probe", "probe": probe})
                except Exception as exc:
                    self.progress.emit({"event": "live_probe", "probe": {"error": str(exc)}})
            if request.get("warmup", True):
                if cached:
                    self.progress.emit({"event": "phase", "phase": "prepare", "message": f"Reusing warmed R1 engine on {device} — model initialization happened once."})
                else:
                    self.progress.emit({
                        "event": "phase", "phase": "warmup",
                        "message": f"One-time model warmup on {device} (lazy, worker thread) — reused by all subsequent replays…",
                    })
                    try:
                        warmed = _warm_r1_engine(engine)
                        # Cache may have switched device after CPU fallback
                        engine = _R1_ENGINE if _R1_ENGINE is not None else engine
                        self.progress.emit({
                            "event": "warning" if not warmed else "phase",
                            "phase": "prepare",
                            "message": f"R1 engine ready on {_R1_ENGINE_DEVICE or device} (warmup performed once and cached).",
                        })
                    except Exception as exc:
                        self.progress.emit({"event": "warning", "message": f"Model warmup warning: {exc}"})

            def callback(ev: Any) -> None:
                if self._cancelled:
                    raise _Cancelled()
                if isinstance(ev, dict):
                    payload = dict(ev)
                    payload.setdefault("event", "progress")
                    self.progress.emit(payload)
                else:
                    self.progress.emit({"event": "message", "message": str(ev)})

            self.progress.emit({
                "event": "source_start",
                "source_id": _spec_attr(spec, "source_id", ""),
                "label": _spec_attr(spec, "label", ""),
                "classification": _spec_attr(spec, "classification", ""),
                "kind": kind,
                "message": f"Streaming {_spec_attr(spec, 'label', '') or _spec_attr(spec, 'source_id', '')} through the real streaming pipeline…",
            })
            result = engine.run_source(spec, progress_callback=callback)
            if self._cancelled:
                self.cancelled.emit()
                return
            self.finished_ok.emit({
                "source": result,
                "request": request,
                "elapsed_s": None,
            })
        except _Cancelled:
            self.cancelled.emit()
        except Exception as exc:
            tb = traceback.format_exc(limit=8)
            self.failed.emit(f"R1 replay failed: {type(exc).__name__}: {exc}\n\n{tb}")


# ---------------------------------------------------------------------------
# Single-capture recovery demo worker (real blind inference + separate reveal)
# ---------------------------------------------------------------------------

class SingleCaptureWorker(QThread):
    """Runs run_single_capture_demo() for the blind phase or the separate reveal.

    The blind call loads ONLY the persisted blind .npy + sample rate; the
    reference is attached by the runner only when reveal_reference=True, after
    the blind analysis has completed inside the runner.
    """

    progress = Signal(str)
    finished_ok = Signal(dict)
    failed = Signal(str)

    def __init__(self, capture_id: str, reveal_reference: bool = False,
                 dataset_dir: Optional[str] = None, device: Optional[str] = None,
                 parent: Optional[Any] = None):
        super().__init__(parent)
        self.capture_id = str(capture_id)
        self.reveal_reference = bool(reveal_reference)
        self.dataset_dir = dataset_dir
        self.device = device

    def run(self) -> None:  # noqa: D401
        phase = "reveal (reference attached post-hoc)" if self.reveal_reference else "blind analysis (no reference)"
        self.progress.emit(f"Loading R2 inference engines for single-capture {phase}…")
        try:
            mod = _import_r2_benchmark()
        except Exception as exc:
            self.failed.emit(f"R2 benchmark module unavailable: {type(exc).__name__}: {exc}")
            return
        fn = getattr(mod, "run_single_capture_demo", None)
        if not callable(fn):
            self.failed.emit(
                "r2_benchmark module does not expose run_single_capture_demo(capture_id, reveal_reference=...); "
                "the demo can fall back to stored artifact evidence only."
            )
            return
        kwargs: Dict[str, Any] = {
            "capture_id": self.capture_id,
            "reveal_reference": self.reveal_reference,
        }
        if self.device:
            kwargs["device"] = self.device
        if self.dataset_dir:
            kwargs["dataset_dir"] = self.dataset_dir
        try:
            try:
                sig = inspect.signature(fn)
                if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                    kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
            except Exception:
                pass
            self.progress.emit(
                f"Running run_single_capture_demo('{self.capture_id}', reveal_reference={self.reveal_reference}) in worker thread…"
            )
            result = fn(**kwargs)
            if not isinstance(result, dict):
                self.failed.emit("run_single_capture_demo returned an unexpected value (expected dict).")
                return
            self.finished_ok.emit({
                "capture_id": self.capture_id,
                "reveal_reference": self.reveal_reference,
                "result": result,
            })
        except Exception as exc:
            tb = traceback.format_exc(limit=8)
            self.failed.emit(f"Single-capture {phase} failed: {type(exc).__name__}: {exc}\n\n{tb}")


# ---------------------------------------------------------------------------
# R2 benchmark worker
# ---------------------------------------------------------------------------

class R2BenchmarkWorker(QThread):
    """Runs the real R2 benchmark (official or quick diagnostic) off the UI thread."""

    progress = Signal(dict)
    finished_ok = Signal(dict)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, mode: str = "quick", device: Optional[str] = None,
                 out_dir: Optional[str] = None, parent: Optional[Any] = None):
        super().__init__(parent)
        self.mode = "official" if str(mode).lower().startswith("official") else "quick"
        self.device = device
        self.out_dir = out_dir
        self.cancel_event = threading.Event()
        self._started_at = time.time()

    def cancel(self) -> None:
        self.cancel_event.set()

    def run(self) -> None:  # noqa: D401
        try:
            mod = _import_r2_benchmark()
        except Exception as exc:
            self.failed.emit(
                f"R2 benchmark module is not available ({R2_MODULE_RELPATH}): {type(exc).__name__}: {exc}\n"
                "Run the benchmark from the CLI or wait for the module to be published; the R2 tab keeps showing the last verified artifact."
            )
            return
        self._started_at = time.time()

        def callback(ev: Any) -> None:
            if isinstance(ev, dict):
                payload = dict(ev)
                payload.setdefault("event", "progress")
                self.progress.emit(payload)
            else:
                self.progress.emit({"event": "progress", "message": str(ev)})

        self.progress.emit({
            "event": "start", "mode": self.mode, "state": "RUNNING",
            "completed": 0, "total": 0, "elapsed_s": 0.0, "eta_s": None, "failed": 0,
            "message": ("Starting OFFICIAL R2 benchmark (full dataset, 4–8 min)…"
                        if self.mode == "official" else "Starting QUICK diagnostic (small subset, ~20–40 s; not official evidence)…"),
        })
        try:
            run_fn = getattr(mod, "run_r2_benchmark", None)
            if callable(run_fn):
                kwargs: Dict[str, Any] = {
                    "mode": self.mode,
                    "progress_callback": callback,
                    "cancel_event": self.cancel_event,
                }
                if self.device:
                    kwargs["device"] = self.device
                if self.out_dir:
                    kwargs["out_dir"] = self.out_dir
                # Only pass kwargs the function accepts
                try:
                    sig = inspect.signature(run_fn)
                    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                        kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
                except Exception:
                    pass
                result = run_fn(**kwargs)
            else:
                fn = getattr(mod, "run_r2_official" if self.mode == "official" else "run_r2_quick", None)
                if not callable(fn):
                    raise RuntimeError(
                        "r2_benchmark module exposes neither run_r2_benchmark() nor run_r2_official()/run_r2_quick()."
                    )
                kwargs = {"progress_callback": callback, "cancel_event": self.cancel_event}
                if self.device:
                    kwargs["device"] = self.device
                try:
                    sig = inspect.signature(fn)
                    if not any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
                        kwargs = {k: v for k, v in kwargs.items() if k in sig.parameters}
                except Exception:
                    pass
                result = fn(**kwargs)
        except Exception as exc:
            if self.cancel_event.is_set():
                self.cancelled.emit()
                return
            tb = traceback.format_exc(limit=8)
            self.failed.emit(f"R2 {self.mode} run failed: {type(exc).__name__}: {exc}\n\n{tb}")
            return
        if self.cancel_event.is_set():
            self.cancelled.emit()
            return
        self.finished_ok.emit({
            "artifact": result if isinstance(result, dict) else {},
            "mode": self.mode,
            "elapsed_s": time.time() - self._started_at,
        })
