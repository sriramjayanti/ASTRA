"""Tolerant loaders and normalizers for Mentor Demonstration artifacts.

The UI treats `outputs/mentor_demo/requirements.json` as the authoritative
source of requirement statuses.  Raw R1/R2 artifacts are read directly for the
evidence views so the rendered screens always reflect what is actually on disk.
Every loader is defensive: missing files, partially written JSON and evolving
schemas produce honest NOT TESTED placeholders instead of exceptions or fake
results.
"""

from __future__ import annotations

import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[3]
ARTIFACT_DIR = REPO_ROOT / "outputs" / "mentor_demo"
R1_ARTIFACT_NAME = "r1_measurements.json"
R2_ARTIFACT_NAME = "r2_benchmark_official.json"
REQUIREMENTS_NAME = "requirements.json"
R1_MODULE_RELPATH = "phase2/mentor_demo/r1_engine.py"
R2_MODULE_RELPATH = "phase2/mentor_demo/r2_benchmark.py"
R2_SCRIPT_RELPATH = "scripts/run_mentor_r2_benchmark.py"
R1_SCRIPT_RELPATH = "scripts/run_r1_mentor_demo.py"

REQUIREMENT_IDS = ["R1.1", "R1.2", "R1.3", "R1.4", "R2.1", "R2.2", "R2.3", "R2.4"]

R1_TARGET = {
    "R1.1": "Live SDR or declared recorded OTA stream into ASTRA.",
    "R1.2": "Automatic detection + visible processing queue, no manual crop.",
    "R1.3": "All four estimates; capture-completion-to-triage latency <= 10 s (queue-inclusive).",
    "R1.4": "3 distinct real transmissions processed live.",
}
R2_TARGET = {
    "R2.1": ">=300 captures, >=8 modulations, SNR 0–20, fixed seed, independent payloads/captures, separated ground truth.",
    "R2.2": ">=90% Top-1 at SNR >= 10 dB + accuracy-vs-SNR curve (1D/2D/Fusion).",
    "R2.3": ">=80% per modulation at SNR >= 12 dB, all eligible captures in denominator.",
    "R2.4": "Controlled Top-1 vs Top-K CRC comparison with actual measured improvement.",
}

CANONICAL_REQUIREMENTS: List[Dict[str, Any]] = [
    {
        "id": "R1.1",
        "title": "Real-Time Signal Ingestion (SDR or Declared OTA)",
        "official_requirement": "A low-cost SDR (RTL-SDR or similar) or a declared recorded over-the-air capture feeds ASTRA in near real time.",
        "target": R1_TARGET["R1.1"],
        "view": "r1",
    },
    {
        "id": "R1.2",
        "title": "Automatic Burst Detection & Processing Queue",
        "official_requirement": "Bursts are detected automatically and queued for analysis without manual cropping.",
        "target": R1_TARGET["R1.2"],
        "view": "r1",
    },
    {
        "id": "R1.3",
        "title": "Per-Burst Triage Within 10 Seconds",
        "official_requirement": "Each burst shows modulation, symbol rate, CFO and SNR estimates within 10 seconds of capture.",
        "target": R1_TARGET["R1.3"],
        "view": "r1",
    },
    {
        "id": "R1.4",
        "title": "Three Distinct Real Transmissions Processed Live",
        "official_requirement": "At least 3 different real transmissions (e.g. known digital beacon, test transmitter, ISM device) are processed live.",
        "target": R1_TARGET["R1.4"],
        "view": "r1",
    },
    {
        "id": "R2.1",
        "title": "Reproducible Impaired-Capture Benchmark Dataset",
        "official_requirement": "A benchmark of at least 300 synthetic impaired captures across 8+ modulations and SNR 0–20 dB is generated with a fixed seed.",
        "target": R2_TARGET["R2.1"],
        "view": "r2",
    },
    {
        "id": "R2.2",
        "title": "Blind Modulation Classification Accuracy",
        "official_requirement": "Modulation classification accuracy at least 90% at SNR >= 10 dB; an accuracy-versus-SNR curve must be shown.",
        "target": R2_TARGET["R2.2"],
        "view": "r2",
    },
    {
        "id": "R2.3",
        "title": "End-to-End Frame Recovery (CRC Pass)",
        "official_requirement": "End-to-end frame recovery rate (CRC pass) reported per modulation and at least 80% at SNR >= 12 dB.",
        "target": R2_TARGET["R2.3"],
        "view": "r2",
    },
    {
        "id": "R2.4",
        "title": "Top-1 vs Top-K Candidate Recovery",
        "official_requirement": "The Top-K candidate beam is compared with Top-1 only; improvement in CRC-pass rate must be reported.",
        "target": R2_TARGET["R2.4"],
        "view": "r2",
    },
]

_EVIDENCE_HINTS = {
    "R1.1": "Real OTA recording provenance (source URL, device, date, SHA-256), captured waveform and streaming metadata.",
    "R1.2": "Detector noise floor/threshold, burst regions and the live processing queue with status transitions.",
    "R1.3": "Per-burst modulation, symbol rate, CFO, SNR estimates and queue-inclusive latency timings.",
    "R1.4": "Three distinct real transmissions, their live/recorded classification and live-RF reception evidence.",
    "R2.1": "Benchmark dataset manifest, modulation/SNR distribution, fixed seed, independent payloads and separated ground truth.",
    "R2.2": "Blind Top-1 accuracy at SNR >= 10 dB (correct/evaluated) with 1D/2D/Fusion accuracy-vs-SNR curves.",
    "R2.3": "Per-modulation CRC pass rate at SNR >= 12 dB with failed and frame-not-found captures kept in the denominator.",
    "R2.4": "Controlled Top-1-only vs Top-K beam CRC comparison on identical captures, with measured improvement.",
}

# ---------------------------------------------------------------------------
# Generic safe helpers
# ---------------------------------------------------------------------------


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        if f != f or f in (float("inf"), float("-inf")):
            return None
        return f
    s = str(value).strip().replace(",", "")
    if not s:
        return None
    pct = s.endswith("%")
    if pct:
        s = s[:-1].strip()
    try:
        f = float(s)
    except ValueError:
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    if pct:
        f = f / 100.0
    return f


def _to_percent(value: Any) -> Optional[float]:
    """Normalizes rates/accuracies to percent, accepting 0..1 fractions or 0..100 values."""
    f = _to_float(value)
    if f is None:
        return None
    if 0.0 <= f <= 1.0:
        return f * 100.0
    return f


def _to_bool(value: Any) -> Optional[bool]:
    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return bool(value)
    s = str(value).strip().lower()
    if s in {"true", "1", "yes", "y", "pass", "passed", "ok", "success", "succeeded", "crc_pass", "crc_passed", "verified"}:
        return True
    if s in {"false", "0", "no", "n", "fail", "failed", "failure", "error", "frame_not_found", "no_frame", "none", "missing", "crc_fail"}:
        return False
    return None


def _to_int(value: Any) -> Optional[int]:
    f = _to_float(value)
    if f is None:
        return None
    try:
        return int(round(f))
    except Exception:
        return None


def _as_dict(value: Any) -> Dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _as_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return []


def _pick(d: Any, *keys: str, default: Any = None) -> Any:
    if not isinstance(d, dict):
        return default
    for key in keys:
        if key in d and d[key] is not None:
            return d[key]
    return default


def _deep_pick(d: Any, paths: Sequence[Sequence[str]], default: Any = None) -> Any:
    """Tries a sequence of dotted key paths against nested dicts."""
    for path in paths:
        cur = d
        ok = True
        for key in path:
            if isinstance(cur, dict) and key in cur and cur[key] is not None:
                cur = cur[key]
            else:
                ok = False
                break
        if ok:
            return cur
    return default


def _read_json(path: Path) -> Tuple[Any, Optional[str]]:
    if not path.is_file():
        return None, f"missing: {path}"
    try:
        raw = path.read_text(encoding="utf-8")
        if not raw.strip():
            return None, f"empty file: {path}"
        return json.loads(raw), None
    except Exception as exc:
        return None, f"unreadable JSON ({path.name}): {exc}"


def relpath(path: Any) -> str:
    """Repository-relative path with forward slashes, when possible."""
    if path is None:
        return ""
    try:
        p = Path(str(path))
        if p.is_absolute():
            try:
                return p.resolve().relative_to(REPO_ROOT.resolve()).as_posix()
            except Exception:
                return p.as_posix()
        return p.as_posix()
    except Exception:
        return str(path)


def resolve_path(path: Any) -> Optional[Path]:
    if path is None:
        return None
    try:
        p = Path(str(path))
    except Exception:
        return None
    return p if p.is_absolute() else (REPO_ROOT / p)


def artifact_paths(base_dir: Optional[Any] = None) -> Dict[str, Path]:
    d = Path(base_dir) if base_dir else ARTIFACT_DIR
    return {
        "dir": d,
        "requirements": d / REQUIREMENTS_NAME,
        "r1": d / R1_ARTIFACT_NAME,
        "r2": d / R2_ARTIFACT_NAME,
    }


# ---------------------------------------------------------------------------
# Requirements
# ---------------------------------------------------------------------------

_STATUS_MAP = {
    "VERIFIED": "VERIFIED",
    "VERIFY": "VERIFIED",
    "PASS": "VERIFIED",
    "PASSED": "VERIFIED",
    "OK": "VERIFIED",
    "MET": "VERIFIED",
    "TARGET MET": "VERIFIED",
    "PARTIAL": "PARTIAL",
    "PARTIALLY VERIFIED": "PARTIAL",
    "PARTIALLY MET": "PARTIAL",
    "FAILED": "FAILED",
    "FAIL": "FAILED",
    "NOT MET": "FAILED",
    "NOT TESTED": "NOT TESTED",
    "NOT_TESTED": "NOT TESTED",
    "NOT-TESTED": "NOT TESTED",
    "UNTESTED": "NOT TESTED",
    "PENDING": "NOT TESTED",
    "MISSING": "NOT TESTED",
    "N/A": "NOT TESTED",
    "NA": "NOT TESTED",
    "RUNNING": "RUNNING",
    "IN PROGRESS": "RUNNING",
    "IN_PROGRESS": "RUNNING",
    "ACTIVE": "RUNNING",
}


def normalize_status(value: Any) -> str:
    s = str(value or "").strip().upper().replace("_", " ")
    if not s:
        return "NOT TESTED"
    if s in _STATUS_MAP:
        return _STATUS_MAP[s]
    if s.startswith("VERIF"):
        return "VERIFIED"
    if s.startswith("PARTIAL"):
        return "PARTIAL"
    if s.startswith("FAIL"):
        return "FAILED"
    if s.startswith("RUN"):
        return "RUNNING"
    if "NOT TEST" in s or s in {"NONE", "UNKNOWN", "TODO"}:
        return "NOT TESTED"
    return "NOT TESTED"


def _normalize_req_map(raw: Any) -> Dict[str, Dict[str, Any]]:
    """Normalizes a requirements block from any artifact into {id: dict}."""
    out: Dict[str, Dict[str, Any]] = {}
    if isinstance(raw, list):
        for item in raw:
            if isinstance(item, dict):
                rid = str(item.get("id") or item.get("requirement_id") or "").strip().upper()
                if rid:
                    out[rid] = dict(item)
        return out
    if isinstance(raw, dict):
        # Handle nested {"R1": {...}} / {"r1": {...}} style blocks
        for key, val in raw.items():
            k = str(key).strip().upper()
            if k in REQUIREMENT_IDS:
                if isinstance(val, dict):
                    out[k] = dict(val)
                else:
                    out[k] = {"id": k, "status": val}
            elif k in {"R1", "R2"} and isinstance(val, dict):
                for sub_key, sub_val in val.items():
                    sk = str(sub_key).strip().upper()
                    if sk in REQUIREMENT_IDS:
                        if isinstance(sub_val, dict):
                            out[sk] = dict(sub_val)
                        else:
                            out[sk] = {"id": sk, "status": sub_val}
        return out
    return out


def _normalize_req_entry(req: Dict[str, Any], canonical: Dict[str, Any]) -> Dict[str, Any]:
    rid = canonical["id"]
    title = str(req.get("title") or canonical["title"])
    official = str(req.get("official_requirement") or req.get("requirement") or canonical["official_requirement"])
    target = str(req.get("target") or canonical["target"])
    measured = req.get("measured")
    if isinstance(measured, (dict, list)):
        measured = _stringify_measured(measured)
    measured = str(measured) if measured not in (None, "") else "No verified measurement recorded."
    status = normalize_status(req.get("status"))
    timestamp = req.get("timestamp_utc") or req.get("timestamp") or req.get("measured_utc") or req.get("generated_utc")
    evidence_summary = req.get("evidence_summary") or req.get("evidence") or req.get("summary") or ""
    if isinstance(evidence_summary, (list, dict)):
        evidence_summary = _stringify_measured(evidence_summary)
    evidence_summary = str(evidence_summary)
    evidence_paths_raw = req.get("evidence_paths") or req.get("evidence") or []
    if isinstance(evidence_paths_raw, str):
        evidence_paths = [evidence_paths_raw]
    elif isinstance(evidence_paths_raw, list):
        evidence_paths = [str(p) for p in evidence_paths_raw if isinstance(p, (str, Path))]
    else:
        evidence_paths = []
    inspect_raw = req.get("inspect") if isinstance(req.get("inspect"), dict) else {}
    inspect = {
        "title": str(inspect_raw.get("title") or f"{rid} — {title} evidence"),
        "view": str(inspect_raw.get("view") or canonical.get("view") or "evidence"),
        "artifact": inspect_raw.get("artifact"),
        "details": inspect_raw.get("details") if isinstance(inspect_raw.get("details"), list) else [],
    }
    return {
        "id": rid,
        "title": title,
        "official_requirement": official,
        "target": target,
        "measured": measured,
        "status": status,
        "status_raw": req.get("status"),
        "timestamp_utc": timestamp,
        "evidence_summary": evidence_summary,
        "evidence_paths": evidence_paths,
        "inspect": inspect,
        "view": canonical.get("view", "evidence"),
        "raw": req,
    }


def _stringify_measured(value: Any) -> str:
    if isinstance(value, dict):
        parts = []
        for k, v in value.items():
            if isinstance(v, (dict, list)):
                parts.append(f"{k}: {json.dumps(v, ensure_ascii=False, default=str)}")
            else:
                parts.append(f"{k}: {v}")
        return "; ".join(parts)
    if isinstance(value, list):
        return "; ".join(str(v) for v in value)
    return str(value)


def build_default_inspect(req: Dict[str, Any], r1: Optional[Dict[str, Any]] = None,
                          r2: Optional[Dict[str, Any]] = None,
                          paths: Optional[Dict[str, Path]] = None) -> Dict[str, Any]:
    """Builds rich, real inspect details from loaded artifacts for a requirement."""
    rid = str(req.get("id", ""))
    paths = paths or artifact_paths()
    details: List[str] = []
    artifact: Optional[str] = None
    r1 = r1 or {}
    r2 = r2 or {}

    if rid.startswith("R1"):
        artifact = relpath(paths["r1"]) if paths["r1"].is_file() else None
        if not r1.get("present"):
            details.append("r1_measurements.json has not been generated yet; no verified R1 evidence is available.")
        else:
            sources = r1.get("sources", [])
            real = r1.get("real_sources", [])
            synth = r1.get("synthetic_source")
            if rid == "R1.1":
                live = r1.get("live_reception", {})
                details.append(
                    f"R1 artifact generated {r1.get('generated_at_utc') or 'unknown time'}; "
                    f"{len(real)} real OTA source(s) and {1 if synth else 0} separate synthetic reference."
                )
                if live:
                    details.append(
                        f"Live reception: {live.get('status', 'unknown')} — "
                        f"official live RF demonstrated: {bool(live.get('official_live_reception_demonstrated'))}."
                    )
                for src in real:
                    prov = src.get("provenance", {})
                    details.append(
                        f"{src.get('slot') or src.get('source_id')}: {src.get('classification')} · {src.get('label') or src.get('source_id')} · "
                        f"file {src.get('input', {}).get('file') or prov.get('local_file') or '—'} · "
                        f"SR {src.get('input', {}).get('sample_rate_hz') or prov.get('sample_rate_hz') or '—'} Hz · "
                        f"CF {src.get('input', {}).get('center_freq_hz') or prov.get('center_freq_hz') or '—'} Hz · "
                        f"SHA-256 {str(src.get('input', {}).get('sha256') or prov.get('sha256') or '—')[:16]}…"
                    )
                details.extend(r1.get("limitations", [])[:4] if isinstance(r1.get("limitations"), list) else [])
            elif rid == "R1.2":
                for src in real:
                    bursts = src.get("bursts", [])
                    qrows = src.get("queue_rows", [])
                    statuses = sorted({str(q.get("status")) for q in qrows if q.get("status")})
                    details.append(
                        f"{src.get('slot') or src.get('source_id')}: {len(bursts)} auto-detected burst(s), "
                        f"{len(qrows)} queue row(s), statuses: {', '.join(statuses) if statuses else '—'}; "
                        f"noise floor {src.get('power', {}).get('noise_floor_dbfs', '—')} dBFS, "
                        f"threshold {src.get('power', {}).get('threshold_db', '—')} dB."
                    )
                    for q in qrows[:4]:
                        details.append(
                            f"  queue {q.get('burst_id')}: start {q.get('start_sample')} → end {q.get('end_sample')}, "
                            f"duration {q.get('duration_ms')} ms, queue entry {q.get('queue_entry_utc') or '—'}, "
                            f"status {q.get('status') or '—'}, latency {q.get('latency_ms')} ms."
                        )
            elif rid == "R1.3":
                lat = r1.get("latency", {})
                if lat:
                    details.append(
                        f"Measured latency: avg {lat.get('avg_ms')} ms, median {lat.get('median_ms')} ms, "
                        f"max {lat.get('max_ms')} ms; bursts within 10 s: {lat.get('bursts_meeting_target')}/{lat.get('total_bursts')}; "
                        f"status {lat.get('status')}; reference: {lat.get('timing_reference')}."
                    )
                for src in real:
                    for b in src.get("bursts", [])[:3]:
                        t = b.get("triage", {})
                        details.append(
                            f"{b.get('burst_id')}: modulation {t.get('modulation') or '—'} ({t.get('confidence')}), "
                            f"symbol rate {t.get('baud_hz') or '—'} Hz, CFO {t.get('cfo_hz') or '—'} Hz, "
                            f"SNR {t.get('snr_db') or '—'} dB, queue-inclusive latency {b.get('latency_ms') or '—'} ms "
                            f"({'within' if b.get('within_target') else 'outside'} 10 s target)."
                        )
            elif rid == "R1.4":
                live = r1.get("live_reception", {})
                real = r1.get("real_sources", [])
                recorded = [s for s in real if not s.get("is_live")]
                live_ok = bool(live.get("official_live_reception_demonstrated")) or any(s.get("is_live") for s in real)
                details.append(
                    f"Distinct real transmissions processed: {len(real)}/3 — "
                    + ", ".join(f"{s.get('slot') or s.get('source_id')} ({s.get('classification')})" for s in real)
                    if real else "No real transmissions processed yet."
                )
                details.append(
                    "Live RF reception established: "
                    + ("YES" if live_ok else "NO — recorded OTA replay is not live RF reception; honest status is PARTIAL.")
                )
                if recorded:
                    details.append(
                        f"{len(recorded)} real recording(s) were replayed through the streaming pipeline at approximately original sample rate."
                    )
                if isinstance(live, dict) and live:
                    details.append(
                        f"RTL-SDR probe: {json.dumps(live.get('rtl_sdr', '—'), ensure_ascii=False, default=str)[:300]}"
                    )
                    details.append(
                        f"KiwiSDR probe: {json.dumps(live.get('kiwisdr', '—'), ensure_ascii=False, default=str)[:300]}"
                    )
        if artifact is None and paths["r1"].is_file():
            artifact = relpath(paths["r1"])

    elif rid.startswith("R2"):
        artifact = relpath(paths["r2"]) if paths["r2"].is_file() else None
        if not r2.get("present"):
            details.append("r2_benchmark_official.json has not been generated yet; no verified R2 evidence is available.")
        else:
            if rid == "R2.1":
                ds = r2.get("dataset", {})
                details.append(
                    f"Dataset: {ds.get('name') or ds.get('id') or 'unnamed'} · {ds.get('total_captures', '—')} captures · "
                    f"{ds.get('modulation_count', len(ds.get('modulations', [])) or '—')} modulations · "
                    f"SNR {ds.get('snr_levels') or '—'} dB · seed {ds.get('seed', '—')} · hash {str(ds.get('hash') or ds.get('dataset_hash') or '—')[:24]}."
                )
                if ds.get("modulations"):
                    details.append("Modulations: " + ", ".join(str(m) for m in ds["modulations"]))
                for key, label in [
                    ("independent_payloads", "Independent payloads"),
                    ("ground_truth_separated", "Ground truth separated from blind inputs"),
                    ("captures_persisted", "Captures persisted/reproducible"),
                ]:
                    if key in ds:
                        details.append(f"{label}: {ds.get(key)}")
                if ds.get("distribution"):
                    details.append(f"Distribution: {json.dumps(ds['distribution'], ensure_ascii=False, default=str)[:400]}")
            elif rid == "R2.2":
                acc = r2.get("accuracy_at_10", {})
                curve = r2.get("accuracy_curve", [])
                if acc:
                    details.append(
                        f"Accuracy at SNR >= 10 dB: {acc.get('correct')}/{acc.get('evaluated')} = {acc.get('accuracy_pct')}% "
                        f"(target {acc.get('target_pct', 90)}%) → {'PASS' if acc.get('pass') else 'FAIL'}."
                    )
                if curve:
                    details.append(
                        "Accuracy-vs-SNR curve: "
                        + "; ".join(
                            f"SNR {row.get('snr_db')} dB → 1D {row.get('1d')}% / 2D {row.get('2d')}% / Fusion {row.get('fusion')}%"
                            for row in curve
                        )
                    )
                cm = r2.get("confusion", {})
                if cm.get("labels"):
                    details.append(f"Confusion matrix: {len(cm.get('labels', []))} classes, {sum(sum(r) for r in cm.get('matrix', []))} evaluated classifications.")
            elif rid == "R2.3":
                rows = r2.get("recovery_rows", [])
                for row in rows:
                    details.append(
                        f"{row.get('modulation')}: {row.get('passed')}/{row.get('total')} CRC pass = {row.get('crc_rate')}% "
                        f"(failed {row.get('failed')}, frame-not-found {row.get('frame_not_found')}, payload exact {row.get('payload_rate')}%) "
                        f"→ {'PASS' if row.get('pass') else 'FAIL'} (target {row.get('threshold', 80)}%)."
                    )
                crc_curve = r2.get("crc_curve", [])
                if crc_curve:
                    details.append(
                        "CRC vs SNR: "
                        + "; ".join(f"SNR {row.get('snr_db')} dB → CRC {row.get('crc_rate')}%" for row in crc_curve)
                    )
            elif rid == "R2.4":
                tk = r2.get("topk", {})
                if tk.get("present"):
                    t1 = tk.get("top1", {})
                    t2 = tk.get("topk", {})
                    details.append(
                        f"Top-1 only: CRC {t1.get('crc_rate')}% ({t1.get('successes')}/{t1.get('evaluated')}); "
                        f"Top-K beam (K={tk.get('K')}): CRC {t2.get('crc_rate')}% ({t2.get('successes')}/{t2.get('evaluated')})."
                    )
                    details.append(
                        f"Improvement: {tk.get('improvement_pp')} pp absolute"
                        + (f", {tk.get('relative_pct')}% relative" if tk.get("relative_pct") is not None else " (baseline zero: relative % undefined)")
                        + f"; payload exact: {t1.get('payload_rate')}% → {t2.get('payload_rate')}%."
                    )
                else:
                    details.append("Top-1 vs Top-K comparison data is not present in the artifact.")
            prov = r2.get("provenance", {})
            if prov:
                details.append(
                    f"Provenance: run {r2.get('run_id') or '—'} · mode {r2.get('mode') or '—'} · "
                    f"git {str(prov.get('git_commit') or '—')[:12]} · seed {prov.get('seed', '—')} · "
                    f"device {prov.get('device') or prov.get('hardware') or '—'} · generated {r2.get('generated_at_utc') or prov.get('timestamp_utc') or '—'}."
                )
        if artifact is None and paths["r2"].is_file():
            artifact = relpath(paths["r2"])

    if artifact is None:
        # Prefer any existing real artifact, otherwise the expected canonical path.
        if rid.startswith("R1"):
            artifact = relpath(paths["r1"])
        elif rid.startswith("R2"):
            artifact = relpath(paths["r2"])

    if not details:
        details = [_EVIDENCE_HINTS.get(rid, "No inspect details available yet.")]

    return {
        "title": f"{rid} evidence — {req.get('title', '')}".strip(" —"),
        "view": "r1" if rid.startswith("R1") else ("r2" if rid.startswith("R2") else "evidence"),
        "artifact": artifact,
        "details": details,
    }


def load_requirements(base_dir: Optional[Any] = None,
                      r1: Optional[Dict[str, Any]] = None,
                      r2: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Loads requirements.json as authoritative; fills missing checks honestly.

    If requirements.json is absent, returns the exact eight canonical checks in
    NOT TESTED state (never fabricated VERIFIED) while still pointing the
    inspect dialog at any raw artifacts that happen to exist.
    """
    paths = artifact_paths(base_dir)
    raw, error = _read_json(paths["requirements"])
    provided: Dict[str, Dict[str, Any]] = {}
    generated = None
    source = "fallback"
    if isinstance(raw, dict):
        generated = raw.get("generated_utc") or raw.get("generated_at_utc") or raw.get("timestamp_utc")
        provided = _normalize_req_map(raw.get("requirements", raw.get("checks", raw)))
        source = "requirements.json"
    elif isinstance(raw, list):
        provided = _normalize_req_map(raw)
        source = "requirements.json"

    # Lazily load raw artifacts only for inspect-detail synthesis when caller did not supply them.
    if r1 is None and paths["r1"].is_file():
        r1 = load_r1(base_dir)
    if r2 is None and paths["r2"].is_file():
        r2 = load_r2(base_dir)

    requirements: List[Dict[str, Any]] = []
    for canonical in CANONICAL_REQUIREMENTS:
        rid = canonical["id"]
        if rid in provided:
            entry = _normalize_req_entry(provided[rid], canonical)
        else:
            entry = _normalize_req_entry(
                {
                    "status": "NOT TESTED",
                    "measured": "No verified measurement recorded.",
                    "evidence_summary": (
                        "requirements.json has not been generated yet; raw artifacts are shown in the R1/R2 tabs."
                        if source == "fallback"
                        else "This check is not present in requirements.json."
                    ),
                },
                canonical,
            )
            entry["status"] = "NOT TESTED"
        # Honest clamp for R1.4: recorded OTA replay is not live RF reception.
        if rid == "R1.4" and entry["status"] == "VERIFIED":
            live_ok = bool((r1 or {}).get("live_established"))
            if not live_ok:
                entry["status"] = "PARTIAL"
                entry["status_clamped"] = True
                entry["evidence_summary"] = (
                    (entry["evidence_summary"] + " " if entry["evidence_summary"] else "")
                    + "Status shown as PARTIAL: no live RF reception is established in the verified R1 artifact "
                    "(recorded OTA replay alone is not live RF)."
                ).strip()
        # Ensure inspect details and artifact are populated from real artifacts when not provided.
        default_inspect = build_default_inspect(entry, r1=r1, r2=r2, paths=paths)
        inspect = dict(entry.get("inspect") or {})
        inspect["title"] = inspect.get("title") or default_inspect["title"]
        inspect["view"] = inspect.get("view") or default_inspect["view"]
        inspect["artifact"] = inspect.get("artifact") or default_inspect["artifact"]
        provided_details = inspect.get("details") or []
        merged_details: List[Any] = []
        if provided_details:
            merged_details.extend(provided_details)
        # Always include at least one real, artifact-derived detail; dedupe simple strings.
        for d in default_inspect["details"]:
            if d not in merged_details:
                merged_details.append(d)
        inspect["details"] = merged_details
        entry["inspect"] = inspect
        if not entry.get("evidence_paths"):
            derived_paths: List[str] = []
            if inspect.get("artifact"):
                derived_paths.append(str(inspect["artifact"]))
            if rid.startswith("R1"):
                wp = paths["dir"] / "r1_waveforms.png"
                if wp.is_file() and relpath(wp) not in derived_paths:
                    derived_paths.append(relpath(wp))
            if rid.startswith("R2"):
                art = (r2 or {}).get("artifacts", {}) if isinstance(r2, dict) else {}
                for p in _collect_string_paths(art):
                    if p not in derived_paths:
                        derived_paths.append(p)
            entry["evidence_paths"] = derived_paths
        if not entry.get("timestamp_utc"):
            if rid.startswith("R1"):
                entry["timestamp_utc"] = (r1 or {}).get("generated_at_utc")
            elif rid.startswith("R2"):
                entry["timestamp_utc"] = (r2 or {}).get("generated_at_utc") or ((r2 or {}).get("provenance") or {}).get("timestamp_utc")
        requirements.append(entry)

    counts = _count_statuses(requirements)
    return {
        "schema_version": (raw or {}).get("schema_version") if isinstance(raw, dict) else None,
        "generated_utc": generated,
        "source": source,
        "error": error if source == "fallback" else None,
        "artifact_dir": str(paths["dir"]),
        "requirements": requirements,
        "by_id": {r["id"]: r for r in requirements},
        "summary": counts,
        "overall": counts,
    }


def _count_statuses(requirements: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    counts = {"total": len(requirements), "verified": 0, "partial": 0, "failed": 0, "not_tested": 0, "running": 0}
    for req in requirements:
        s = str(req.get("status", "NOT TESTED")).upper()
        if s == "VERIFIED":
            counts["verified"] += 1
        elif s == "PARTIAL":
            counts["partial"] += 1
        elif s == "FAILED":
            counts["failed"] += 1
        elif s == "RUNNING":
            counts["running"] += 1
        else:
            counts["not_tested"] += 1
    return counts


def _collect_string_paths(obj: Any, limit: int = 40) -> List[str]:
    out: List[str] = []

    def walk(o: Any) -> None:
        if len(out) >= limit:
            return
        if isinstance(o, str):
            if "/" in o or "\\" in o or "." in o:
                out.append(o)
        elif isinstance(o, dict):
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    walk(obj)
    # Only retain path-looking strings
    return [p for p in out if any(p.lower().endswith(ext) for ext in (".json", ".csv", ".png", ".md", ".txt", ".joblib", ".pt"))]


# ---------------------------------------------------------------------------
# Artifact tree
# ---------------------------------------------------------------------------

_TREE_ROOTS = [
    ("outputs/mentor_demo", "outputs/mentor_demo"),
    ("docs/mentor_demo", "docs/mentor_demo"),
    ("recordings/ota", "recordings/ota"),
    ("phase2/mentor_demo", "phase2/mentor_demo"),
]
_TREE_FILES = [
    "scripts/run_r1_mentor_demo.py",
    "scripts/run_mentor_r2_benchmark.py",
    "scripts/validate_mentor_demo.py",
    "scripts/start_mentor_demo.ps1",
    "start_mentor_demo.ps1",
    "outputs/mentor_demo/requirements.json",
    "outputs/mentor_demo/r1_measurements.json",
    "outputs/mentor_demo/r2_benchmark_official.json",
    "docs/mentor_demo/R2_INTEGRITY_AUDIT.md",
]
_SKIP_PART_NAMES = {"__pycache__", ".pytest_cache", ".ipynb_checkpoints", "_downloads"}


def collect_evidence_tree(base_dir: Optional[Any] = None, max_entries: int = 1200) -> List[Dict[str, Any]]:
    """Returns nested file-tree nodes for the Technical Evidence view."""
    base = REPO_ROOT

    def scan_dir(path: Path, depth: int = 0) -> List[Dict[str, Any]]:
        nodes: List[Dict[str, Any]] = []
        try:
            entries = sorted(path.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        except Exception:
            return nodes
        for entry in entries:
            if entry.name in _SKIP_PART_NAMES or entry.name.endswith(".pyc"):
                continue
            if entry.is_dir():
                if depth >= 5:
                    continue
                children = scan_dir(entry, depth + 1)
                nodes.append({
                    "name": entry.name,
                    "path": entry,
                    "rel": relpath(entry),
                    "is_dir": True,
                    "children": children,
                })
            elif entry.is_file():
                try:
                    size = entry.stat().st_size
                    mtime = datetime.fromtimestamp(entry.stat().st_mtime, timezone.utc).isoformat()
                except Exception:
                    size = 0
                    mtime = None
                nodes.append({
                    "name": entry.name,
                    "path": entry,
                    "rel": relpath(entry),
                    "is_dir": False,
                    "size": size,
                    "mtime": mtime,
                })
        return nodes

    roots: List[Dict[str, Any]] = []
    seen: set = set()
    for rel_dir, label in _TREE_ROOTS:
        d = base / rel_dir
        if not d.is_dir():
            continue
        if d.resolve() in seen:
            continue
        seen.add(d.resolve())
        roots.append({
            "name": label,
            "path": d,
            "rel": relpath(d),
            "is_dir": True,
            "children": scan_dir(d),
        })
    # Standalone files outside the scanned directories
    file_nodes: List[Dict[str, Any]] = []
    for rel_file in _TREE_FILES:
        f = base / rel_file
        if not f.is_file():
            continue
        if any((base / rel_dir).resolve() in f.resolve().parents for rel_dir, _ in _TREE_ROOTS):
            continue
        try:
            size = f.stat().st_size
            mtime = datetime.fromtimestamp(f.stat().st_mtime, timezone.utc).isoformat()
        except Exception:
            size = 0
            mtime = None
        file_nodes.append({"name": rel_file, "path": f, "rel": relpath(f), "is_dir": False, "size": size, "mtime": mtime})
    if file_nodes:
        roots.append({"name": "scripts & entrypoints", "path": base, "rel": "", "is_dir": True, "children": file_nodes})

    # Hard cap for very large artifact directories
    count = 0

    def trim(nodes: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        nonlocal count
        out: List[Dict[str, Any]] = []
        for n in nodes:
            if count >= max_entries:
                break
            count += 1
            if n["is_dir"]:
                n = dict(n)
                n["children"] = trim(n.get("children", []))
            out.append(n)
        return out

    return trim(roots)


def list_artifact_files(base_dir: Optional[Any] = None) -> List[Path]:
    """Flat list of existing artifact/evidence files for quick checks/exports."""
    d = Path(base_dir) if base_dir else ARTIFACT_DIR
    out: List[Path] = []
    if d.is_dir():
        for p in sorted(d.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                out.append(p)
    return out


# ---------------------------------------------------------------------------
# R1 normalization
# ---------------------------------------------------------------------------

R1_REAL_CLASSIFICATIONS = {"LIVE SDR", "RECORDED OTA REPLAY"}
R1_SOURCE_KINDS = {
    "live_sdr": "LIVE SDR",
    "recorded_ota_replay": "RECORDED OTA REPLAY",
    "iq_file": "IQ FILE",
    "wav_file": "WAV FILE",
    "sigmf_capture": "SIGMF CAPTURE",
    "synthetic_test_capture": "SYNTHETIC TEST CAPTURE",
}


def _classify_source(raw_type: Any, raw: Optional[Dict[str, Any]] = None) -> str:
    raw = raw or {}
    c = str(raw.get("classification") or raw_type or "").strip().upper()
    if "SYNTH" in c or "TEST CAPTURE" in c or "TEST_CAPTURE" in c:
        return "SYNTHETIC TEST CAPTURE"
    if c in {"LIVE SDR", "LIVE_SDR", "LIVE", "SDR"} or "LIVE SDR" in c:
        return "LIVE SDR"
    if "RECORDED" in c or "OTA REPLAY" in c or c in {"RECORDED OTA REPLAY", "RECORDED_OTA_REPLAY"}:
        return "RECORDED OTA REPLAY"
    if "SIGMF" in c:
        return "SIGMF CAPTURE"
    if "WAV" in c:
        return "WAV FILE"
    if "IQ" in c:
        return "IQ FILE"
    kind = str(raw.get("kind") or "").strip().lower()
    if kind in R1_SOURCE_KINDS:
        return R1_SOURCE_KINDS[kind]
    return c or "UNKNOWN"


def _classify_source_kind(category: str, path: Any = None) -> str:
    c = str(category or "").upper()
    suffix = Path(str(path)).suffix.lower() if path else ""
    if "SYNTH" in c:
        return "synthetic_test_capture"
    if "LIVE" in c:
        return "live_sdr"
    if "SIGMF" in c or suffix.startswith(".sigmf"):
        return "sigmf_capture"
    if "WAV" in c or suffix == ".wav":
        return "wav_file"
    if "OTA" in c or "RECORD" in c:
        return "recorded_ota_replay"
    return "iq_file"


def _latency_from_timing(timing: Any) -> Optional[float]:
    """Extracts capture-completion→triage latency in ms from a timing map."""
    if not isinstance(timing, dict):
        return None
    # 1) explicit end-to-end fields (preferred)
    for key in (
        "capture_completion_to_triage_ms",
        "capture_to_triage_ms",
        "end_to_end_latency_ms",
        "queue_inclusive_latency_ms",
        "total_latency_ms",
        "latency_ms",
    ):
        v = _to_float(timing.get(key))
        if v is not None:
            return v
    for key in (
        "capture_completion_to_triage_s",
        "end_to_end_latency_s",
        "total_latency_s",
        "queue_inclusive_latency_s",
        "latency_s",
    ):
        v = _to_float(timing.get(key))
        if v is not None:
            return v * 1000.0
    # 2) compute from timestamps if available
    start_keys = ("capture_completion_utc", "burst_arrival_utc", "arrival_utc", "capture_complete_utc")
    end_keys = ("triage_ready_utc", "triage_available_utc", "analysis_complete_utc", "triage_completion_utc")
    start = None
    for k in start_keys:
        if timing.get(k):
            start = timing.get(k)
            break
    end = None
    for k in end_keys:
        if timing.get(k):
            end = timing.get(k)
            break
    if start is not None and end is not None:
        try:
            s = datetime.fromisoformat(str(start).replace("Z", "+00:00"))
            e = datetime.fromisoformat(str(end).replace("Z", "+00:00"))
            return max(0.0, (e - s).total_seconds() * 1000.0)
        except Exception:
            pass
        try:
            s = float(start)
            e = float(end)
            delta = e - s
            if 0 <= delta < 1e5:
                return delta * (1000.0 if delta < 1000 else 1.0)
        except Exception:
            pass
    return None


def _normalize_model_entry(raw: Any) -> Dict[str, Any]:
    out: Dict[str, Any] = {"label": None, "confidence": None, "top_k": [], "raw": raw}
    if raw is None:
        return out
    if isinstance(raw, str):
        out["label"] = raw
        return out
    if isinstance(raw, (int, float)):
        return out
    if isinstance(raw, dict):
        label = _pick(raw, "predicted_class", "prediction", "modulation", "label", "predicted_modulation", "top1", "class", "name", "estimated_modulation")
        conf = _pick(raw, "confidence", "prob", "probability", "score", "confidence_pct", "top1_confidence")
        out["label"] = str(label) if label is not None else None
        cf = _to_float(conf)
        if cf is not None:
            out["confidence"] = cf
        tk = _pick(raw, "top_k", "topk", "probabilities", "distribution", "scores", "candidates")
        if isinstance(tk, dict):
            pairs = sorted(tk.items(), key=lambda kv: _to_float(kv[1]) or -1.0, reverse=True)
            out["top_k"] = [
                {"modulation": str(k), "probability": _to_float(v)} for k, v in pairs
            ]
        elif isinstance(tk, list):
            norm_tk = []
            for item in tk:
                if isinstance(item, dict):
                    m = _pick(item, "class", "modulation", "label", "name", "prediction", "mod")
                    p = _to_float(_pick(item, "probability", "prob", "score", "confidence", "value"))
                    if m is not None:
                        norm_tk.append({"modulation": str(m), "probability": p})
                elif isinstance(item, (list, tuple)) and len(item) >= 2:
                    norm_tk.append({"modulation": str(item[0]), "probability": _to_float(item[1])})
            out["top_k"] = norm_tk
            if out["label"] is None and norm_tk:
                out["label"] = norm_tk[0]["modulation"]
            if out["confidence"] is None and norm_tk and norm_tk[0]["probability"] is not None:
                out["confidence"] = norm_tk[0]["probability"]
        # extra evidence fields worth inspecting
        for extra in ("branch_agreement", "confidence_margin", "probability_entropy", "fusion_mode", "window_index", "model_name", "model_version", "status"):
            if extra in raw and raw[extra] is not None:
                out[extra] = raw[extra]
    return out


def _normalize_model_evidence(raw_me: Any, triage: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Maps r1 model_evidence (resnet_1d / spectrogram_2d / fusion / ...) to UI keys."""
    me = _as_dict(raw_me)
    out: Dict[str, Any] = {"1d": None, "2d": None, "fusion": None, "raw": me}
    if me:
        # direct r1 schema
        m1 = _pick(me, "resnet_1d", "resnet1d", "resnet", "model_1d", "1d_resnet", "1d")
        m2 = _pick(me, "spectrogram_2d", "spectrogram2d", "cnn_2d", "cnn2d", "model_2d", "2d_cnn", "2d")
        mf = _pick(me, "fusion", "fusion_model", "ensemble")
        if m1 is not None:
            out["1d"] = _normalize_model_entry(m1)
        if m2 is not None:
            out["2d"] = _normalize_model_entry(m2)
        if mf is not None:
            out["fusion"] = _normalize_model_entry(mf)
        # Generic scan for keys with 1d/2d/fusion
        for key, val in me.items():
            kl = str(key).lower()
            if out["1d"] is None and ("1d" in kl or "resnet" in kl) and "symbol" not in kl and "window" not in kl:
                out["1d"] = _normalize_model_entry(val)
            elif out["2d"] is None and ("2d" in kl or "cnn" in kl or "spectrogram" in kl) and "symbol" not in kl:
                out["2d"] = _normalize_model_entry(val)
            elif out["fusion"] is None and "fusion" in kl and "window" not in kl:
                out["fusion"] = _normalize_model_entry(val)
        out["fusion_windows"] = _as_list(me.get("fusion_windows"))
        out["rf_family"] = me.get("rf_family")
        out["note"] = me.get("note")
        out["symbol_rate_xgboost"] = _normalize_xgboost_evidence(me.get("symbol_rate_xgboost"))
        # xgboost under alternate names
        if out["symbol_rate_xgboost"] is None:
            for key in ("xgboost", "symbol_rate", "symbol_rate_evidence", "xgb", "symbol_rate_candidates"):
                if key in me:
                    out["symbol_rate_xgboost"] = _normalize_xgboost_evidence(me.get(key))
                    if out["symbol_rate_xgboost"]:
                        break
    # Fallbacks from triage truth fields
    if triage:
        if out["1d"] is None:
            m1 = _pick(triage, "resnet_1d", "prediction_1d", "model_1d", "pred_1d", "one_d")
            if m1 is not None:
                out["1d"] = _normalize_model_entry(m1)
        if out["2d"] is None:
            m2 = _pick(triage, "spectrogram_2d", "cnn_2d", "prediction_2d", "model_2d", "pred_2d", "two_d")
            if m2 is not None:
                out["2d"] = _normalize_model_entry(m2)
        if out["fusion"] is None:
            mf = _pick(triage, "fusion_prediction", "fusion", "ensemble_prediction")
            if mf is not None:
                out["fusion"] = _normalize_model_entry(mf)
        if out["fusion"] is None and triage.get("estimated_modulation"):
            out["fusion"] = _normalize_model_entry({
                "predicted_class": triage.get("estimated_modulation"),
                "confidence": triage.get("confidence"),
                "top_k": triage.get("top_k_modulations"),
            })
    return out


def _normalize_xgboost_evidence(raw: Any) -> Optional[Dict[str, Any]]:
    if raw is None:
        return None
    if isinstance(raw, list):
        raw = {"top_k": raw}
    if not isinstance(raw, dict):
        return None
    top_k = raw.get("top_k") or raw.get("candidates") or raw.get("ranked") or raw.get("candidates_ranked")
    candidates: List[Dict[str, Any]] = []
    if isinstance(top_k, list):
        for idx, item in enumerate(top_k):
            if isinstance(item, dict):
                rate = _pick(item, "rate_hz", "symbol_rate_hz", "baud", "baud_hz", "candidate_hz", "rate", "symbol_rate")
                score = _pick(item, "score", "xgb_score", "probability", "prob", "confidence", "weight", "support")
                rank = _to_int(_pick(item, "rank", "position")) or (idx + 1)
                candidates.append({
                    "rank": rank,
                    "rate_hz": _to_float(rate),
                    "score": _to_float(score),
                    "samples_per_symbol": _to_float(item.get("samples_per_symbol")),
                    "supported_by": item.get("supported_by") or item.get("sources") or item.get("evidence"),
                    "raw": item,
                })
            else:
                candidates.append({"rank": idx + 1, "rate_hz": _to_float(item), "score": None, "raw": item})
    out = {
        "best_symbol_rate_hz": _to_float(_pick(raw, "best_symbol_rate_hz", "best_rate_hz", "best", "estimate_hz", "estimated_symbol_rate_hz")),
        "samples_per_symbol": _to_float(raw.get("samples_per_symbol")),
        "confidence": _to_float(_pick(raw, "confidence", "best_score", "score")),
        "status": raw.get("status"),
        "confidence_margin": _to_float(raw.get("confidence_margin")),
        "model_version": raw.get("model_version") or raw.get("version"),
        "xgboost_model_loaded": raw.get("xgboost_model_loaded"),
        "evidence_source": raw.get("evidence_source"),
        "candidates": candidates,
        "raw": raw,
    }
    if not candidates and out["best_symbol_rate_hz"] is None:
        # Could still carry other useful fields
        if not any(k in raw for k in ("model_version", "xgboost_model_loaded", "evidence_source")):
            return None
    return out


def _normalize_symbol_rate_candidates(triage: Any, xgb: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Builds ranked symbol-rate candidates (prefers XGBoost top_k)."""
    candidates: List[Dict[str, Any]] = []
    if xgb and xgb.get("candidates"):
        for c in xgb["candidates"]:
            candidates.append({
                "rank": c.get("rank") or len(candidates) + 1,
                "rate_hz": c.get("rate_hz"),
                "score": c.get("score"),
                "samples_per_symbol": c.get("samples_per_symbol"),
                "supported_by": c.get("supported_by"),
                "source": "XGBoost symbol-rate ranker",
            })
    if not candidates and isinstance(triage, dict):
        raw_tk = _pick(triage, "top_k_symbol_rates", "symbol_rate_candidates", "top_k_symbol_rate", "symbol_rate_top_k")
        if isinstance(raw_tk, list):
            for idx, item in enumerate(raw_tk):
                if isinstance(item, dict):
                    rate = _pick(item, "rate_hz", "symbol_rate_hz", "baud", "baud_hz", "candidate_hz", "rate", "symbol_rate")
                    score = _pick(item, "score", "probability", "prob", "confidence", "xgb_score", "weight")
                    candidates.append({
                        "rank": _to_int(item.get("rank")) or idx + 1,
                        "rate_hz": _to_float(rate),
                        "score": _to_float(score),
                        "samples_per_symbol": _to_float(item.get("samples_per_symbol")),
                        "supported_by": item.get("supported_by") or item.get("sources") or item.get("evidence"),
                        "source": item.get("model") or item.get("source") or "XGBoost / DSP evidence",
                    })
                else:
                    candidates.append({
                        "rank": idx + 1,
                        "rate_hz": _to_float(item),
                        "score": None,
                        "samples_per_symbol": None,
                        "supported_by": None,
                        "source": "symbol-rate estimation",
                    })
    candidates.sort(key=lambda c: c.get("rank") or 999)
    for i, c in enumerate(candidates):
        if not c.get("rank"):
            c["rank"] = i + 1
    return candidates


def _normalize_waveform(signal: Any, sample_rate_hz: Optional[float] = None,
                        input_info: Optional[Dict[str, Any]] = None) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Extracts waveform preview and power-vs-time arrays from an r1 signal block."""
    sig = _as_dict(signal)
    waveform: Optional[Dict[str, Any]] = None
    power: Optional[Dict[str, Any]] = None
    if not sig:
        return waveform, power

    wf_raw = _pick(sig, "waveform_preview", "waveform", "raw_waveform", "preview")
    if isinstance(wf_raw, dict):
        t_ms = _as_list(_pick(wf_raw, "t_ms", "time_ms", "times_ms"))
        t_s = _as_list(_pick(wf_raw, "t_s", "time_s", "times_s"))
        amp = _as_list(_pick(wf_raw, "amplitude", "amp", "magnitude", "abs", "envelope"))
        i_vals = _as_list(_pick(wf_raw, "i", "real", "inphase"))
        q_vals = _as_list(_pick(wf_raw, "q", "imag", "quadrature"))
        if not amp and i_vals and q_vals:
            amp = [math.hypot(_to_float(a) or 0.0, _to_float(b) or 0.0) for a, b in zip(i_vals, q_vals)]
        times_s: List[float] = []
        if t_ms:
            times_s = [(_to_float(v) or 0.0) / 1000.0 for v in t_ms]
        elif t_s:
            times_s = [_to_float(v) or 0.0 for v in t_s]
        elif amp:
            fs = _to_float(_pick(wf_raw, "sample_rate_hz", "sample_rate")) or _to_float(sample_rate_hz) or 1.0
            times_s = [idx / fs for idx in range(len(amp))]
        if amp and times_s:
            n = min(len(amp), len(times_s))
            waveform = {
                "times_s": times_s[:n],
                "amplitude": [_to_float(v) or 0.0 for v in amp[:n]],
                "i": [_to_float(v) or 0.0 for v in i_vals[:n]] if i_vals else None,
                "q": [_to_float(v) or 0.0 for v in q_vals[:n]] if q_vals else None,
                "sample_rate_hz": _to_float(_pick(wf_raw, "sample_rate_hz", "sample_rate")) or _to_float(sample_rate_hz),
                "duration_s": times_s[min(n, len(times_s)) - 1] if n else None,
            }
    elif isinstance(wf_raw, list) and wf_raw:
        fs = _to_float(sample_rate_hz) or 1.0
        vals = [_to_float(v) for v in wf_raw]
        vals = [v for v in vals if v is not None]
        if vals:
            waveform = {
                "times_s": [idx / fs for idx in range(len(vals))],
                "amplitude": vals,
                "i": None,
                "q": None,
                "sample_rate_hz": fs,
                "duration_s": (len(vals) - 1) / fs,
            }

    pw_raw = _pick(sig, "power_vs_time", "power_trace", "power_curve", "power")
    if isinstance(pw_raw, dict):
        p_t_ms = _as_list(_pick(pw_raw, "t_ms", "time_ms", "times_ms"))
        p_t_s = _as_list(_pick(pw_raw, "t_s", "time_s", "times_s"))
        p_db = _as_list(_pick(pw_raw, "power_dbfs", "power_db", "power", "values", "dbfs"))
        if p_db:
            if p_t_ms:
                p_times = [(_to_float(v) or 0.0) / 1000.0 for v in p_t_ms]
            elif p_t_s:
                p_times = [_to_float(v) or 0.0 for v in p_t_s]
            else:
                fs = _to_float(sample_rate_hz) or 1.0
                # power trace is block-wise; approximate times evenly over the waveform duration
                dur = (waveform or {}).get("duration_s")
                if dur is None:
                    dur = len(p_db) / 20.0
                p_times = [dur * k / max(1, len(p_db) - 1) for k in range(len(p_db))]
            n = min(len(p_db), len(p_times))
            power = {
                "times_s": p_times[:n],
                "power_dbfs": [_to_float(v) or 0.0 for v in p_db[:n]],
                "noise_floor_dbfs": _to_float(_pick(pw_raw, "noise_floor_dbfs", "noise_floor_db", "noise_floor")),
                "threshold_db": _to_float(_pick(pw_raw, "threshold_db", "threshold")),
                "threshold_dbfs": _to_float(_pick(pw_raw, "threshold_dbfs", "threshold_level_dbfs")),
            }
    elif isinstance(pw_raw, list) and pw_raw:
        vals = []
        tvals = []
        for idx, item in enumerate(pw_raw):
            if isinstance(item, dict):
                v = _to_float(_pick(item, "power_dbfs", "power_db", "power", "db"))
                t = _to_float(_pick(item, "t_ms", "time_ms", "t_s", "time_s", "t"))
                if v is not None:
                    vals.append(v)
                    tvals.append(t if t is not None else idx)
            else:
                v = _to_float(item)
                if v is not None:
                    vals.append(v)
                    tvals.append(idx)
        if vals:
            power = {"times_s": tvals, "power_dbfs": vals, "noise_floor_dbfs": None, "threshold_db": None, "threshold_dbfs": None}

    noise_floor = _to_float(_pick(sig, "noise_floor_dbfs", "noise_floor_db", "noise_floor"))
    threshold_db = _to_float(_pick(sig, "threshold_db", "threshold"))
    threshold_dbfs = _to_float(_pick(sig, "threshold_dbfs"))
    if power is None and waveform is not None:
        # Reconstruct a detector-style power trace when the artifact only exposes the waveform preview.
        power = _derive_power_trace(waveform, noise_floor_db=noise_floor, threshold_db=threshold_db)
    if power is not None:
        if power.get("noise_floor_dbfs") is None:
            power["noise_floor_dbfs"] = noise_floor
        if power.get("threshold_db") is None:
            power["threshold_db"] = threshold_db
        if power.get("threshold_dbfs") is None:
            power["threshold_dbfs"] = threshold_dbfs
        nf = power.get("noise_floor_dbfs")
        th = power.get("threshold_db")
        if power.get("threshold_dbfs") is None and nf is not None and th is not None:
            power["threshold_dbfs"] = nf + th
    return waveform, power


def _derive_power_trace(waveform: Dict[str, Any], noise_floor_db: Optional[float] = None,
                        threshold_db: Optional[float] = None, blocks: int = 240) -> Dict[str, Any]:
    times = waveform.get("times_s") or []
    amp = waveform.get("amplitude") or []
    n = min(len(times), len(amp))
    if n < 4:
        return {"times_s": [], "power_dbfs": [], "noise_floor_dbfs": noise_floor_db, "threshold_db": threshold_db}
    blocks = max(8, min(int(blocks), n // 2))
    size = max(1, n // blocks)
    p_times: List[float] = []
    p_db: List[float] = []
    for start in range(0, n, size):
        seg_a = amp[start:start + size]
        seg_t = times[start:start + size]
        if not seg_a or not seg_t:
            continue
        rms = math.sqrt(sum(v * v for v in seg_a) / len(seg_a))
        db = 20.0 * math.log10(max(rms, 1e-9))
        p_times.append(seg_t[len(seg_t) // 2])
        p_db.append(db)
    return {
        "times_s": p_times,
        "power_dbfs": p_db,
        "noise_floor_dbfs": noise_floor_db,
        "threshold_db": threshold_db,
        "threshold_dbfs": (noise_floor_db + threshold_db) if (noise_floor_db is not None and threshold_db is not None) else None,
        "derived": True,
    }


def _normalize_r1_burst(raw_b: Dict[str, Any], idx: int, source_id: str, fs: Optional[float]) -> Dict[str, Any]:
    b = _as_dict(raw_b)
    triage = _as_dict(_pick(b, "triage", "triage_result", "result", "estimates"))
    card = _as_dict(_pick(b, "triage_card", "card", "summary_card"))
    queue = _as_dict(_pick(b, "queue", "queue_row", "queue_entry"))
    timing = _as_dict(_pick(b, "timing", "timestamps", "timings"))
    me = _as_dict(_pick(b, "model_evidence", "model_predictions", "models", "predictions"))
    burst_id = str(_pick(b, "burst_id", "id", "burst", default=f"{source_id}_b{idx + 1:04d}"))
    fs_v = _to_float(fs) or _to_float(_pick(timing, "sample_rate_hz", "fs")) or 1.0

    start_sample = _to_int(_pick(timing, "burst_start_sample", "start_sample")) or _to_int(_pick(queue, "start_sample")) or _to_int(_pick(b, "start_sample"))
    end_sample = _to_int(_pick(timing, "burst_end_sample", "end_sample")) or _to_int(_pick(queue, "end_sample")) or _to_int(_pick(b, "end_sample"))
    if start_sample is None:
        start_sample = _to_int(_pick(b, "start_idx", "sample_start"))
    if end_sample is None:
        end_sample = _to_int(_pick(b, "end_idx", "sample_end"))
    sample_count = _to_int(_pick(b, "sample_count", "num_samples", "n_samples"))
    if sample_count is None and start_sample is not None and end_sample is not None:
        sample_count = max(0, end_sample - start_sample)
    if end_sample is None and start_sample is not None and sample_count is not None:
        end_sample = start_sample + sample_count
    start_s = _to_float(_pick(b, "start_s", "start_time_s", "start_sec"))
    end_s = _to_float(_pick(b, "end_s", "end_time_s", "end_sec"))
    start_ms = _to_float(_pick(b, "start_ms", "start_time_ms"))
    end_ms = _to_float(_pick(b, "end_ms", "end_time_ms"))
    if start_s is None and start_ms is not None:
        start_s = start_ms / 1000.0
    if end_s is None and end_ms is not None:
        end_s = end_ms / 1000.0
    if start_s is None and start_sample is not None:
        start_s = start_sample / fs_v
    if end_s is None and end_sample is not None:
        end_s = end_sample / fs_v
    if end_s is None and start_s is not None:
        dur_ms = _to_float(triage.get("duration_ms")) or _to_float(card.get("duration_ms")) or _to_float(_pick(b, "duration_ms"))
        if dur_ms is not None:
            end_s = start_s + dur_ms / 1000.0
    if start_s is None and end_s is not None:
        start_s = max(0.0, end_s - 0.001)
    if end_s is None and start_s is not None:
        end_s = start_s + 0.001

    # Timing / latency
    latency_ms = _latency_from_timing(timing)
    if latency_ms is None:
        for key in (
            "capture_completion_to_triage_ms", "end_to_end_latency_ms", "total_latency_ms",
            "latency_ms", "triage_latency_ms", "queue_inclusive_latency_ms",
        ):
            v = _to_float(_pick(card, key)) or _to_float(_pick(queue, key)) or _to_float(_pick(b, key)) or _to_float(triage.get(key))
            if v is not None:
                latency_ms = v
                break
    if latency_ms is None:
        latency_ms = _to_float(card.get("end_to_end_latency_ms"))
    if latency_ms is None:
        latency_ms = _to_float(queue.get("latency_ms"))
    if latency_ms is None:
        latency_ms = _to_float(triage.get("triage_latency_ms"))
    within = _to_bool(_pick(timing, "within_10s_sla", "within_target", "within_10s"))
    if within is None:
        within = _to_bool(_pick(card, "within_10s_sla", "within_target"))
    if within is None:
        within = _to_bool(_pick(queue, "within_10s_sla", "within_target"))
    if within is None and latency_ms is not None:
        within = latency_ms <= 10000.0

    status = (
        _pick(card, "status")
        or _pick(b, "status")
        or _pick(queue, "status")
        or _pick(triage, "status")
        or "TRIAGE_READY"
    )

    # DSP / triage scalar fields
    duration_ms = _to_float(_pick(card, "duration_ms", "duration")) or _to_float(_pick(triage, "duration_ms", "duration"))
    if duration_ms is None and start_s is not None and end_s is not None:
        duration_ms = max(0.0, (end_s - start_s) * 1000.0)
    duration_s = duration_ms / 1000.0 if duration_ms is not None else None

    modulation = (
        _pick(card, "estimated_modulation", "modulation")
        or _pick(triage, "estimated_modulation", "modulation", "predicted_modulation")
    )
    confidence = _pick(card, "confidence") or _pick(triage, "confidence")
    baud_hz = _pick(card, "estimated_symbol_rate_hz", "symbol_rate_hz", "baud_hz") or _pick(triage, "estimated_symbol_rate_hz", "symbol_rate_hz", "baud_hz")
    cfo_hz = _pick(card, "estimated_cfo_hz", "cfo_hz") or _pick(triage, "estimated_cfo_hz", "cfo_hz")
    snr_db = _pick(card, "estimated_snr_db", "snr_db") or _pick(triage, "estimated_snr_db", "snr_db")
    bw_hz = _pick(card, "bandwidth_hz") or _pick(triage, "bandwidth_hz")

    models = _normalize_model_evidence(me, triage)
    xgb = models.get("symbol_rate_xgboost")
    sr_candidates = _normalize_symbol_rate_candidates(triage, xgb)

    profile = _as_dict(triage.get("profile"))
    queue_entry = (
        _pick(queue, "queue_entry_utc", "queue_entry_time")
        or _pick(timing, "queue_entry_utc", "queue_entry_time")
        or _pick(b, "queue_entry_utc", "queued_at")
    )
    return {
        "raw": b,
        "burst_id": burst_id,
        "source_id": source_id,
        "capture_id": str(_pick(b, "capture_id", default=source_id)),
        "status": str(status),
        "start_sample": start_sample,
        "end_sample": end_sample,
        "sample_count": sample_count,
        "start_s": start_s,
        "end_s": end_s,
        "start_ms": (start_s * 1000.0) if start_s is not None else None,
        "end_ms": (end_s * 1000.0) if end_s is not None else None,
        "duration_ms": duration_ms,
        "duration_s": duration_s,
        "queue_entry_utc": queue_entry,
        "queue": queue,
        "timing": timing,
        "latency_ms": latency_ms,
        "within_target": bool(within) if within is not None else None,
        "triage": {
            "modulation": str(modulation) if modulation is not None else None,
            "confidence": _to_float(confidence),
            "baud_hz": _to_float(baud_hz),
            "cfo_hz": _to_float(cfo_hz),
            "snr_db": _to_float(snr_db),
            "bandwidth_hz": _to_float(bw_hz),
            "duration_ms": duration_ms,
            "status": str(_pick(card, "status") or _pick(triage, "status") or status),
            "timestamp_utc": _pick(card, "timestamp_utc") or _pick(triage, "timestamp_utc"),
            "top_k_modulations": _as_list(triage.get("top_k_modulations")),
            "profile": profile,
            "raw": triage,
        },
        "triage_card": card,
        "models": models,
        "model_evidence": me,
        "symbol_rate_candidates": sr_candidates,
        "xgboost": xgb,
        "noise_floor_dbfs": _to_float(_pick(b, "noise_floor_dbfs")),
        "threshold_db": _to_float(_pick(b, "threshold_db")),
    }


def _normalize_queue_row(raw_q: Dict[str, Any], burst: Optional[Dict[str, Any]] = None,
                         fs: Optional[float] = None) -> Dict[str, Any]:
    q = _as_dict(raw_q)
    b = burst or {}
    fs_v = _to_float(fs) or 1.0
    burst_id = str(_pick(q, "burst_id", "id", default=b.get("burst_id") or ""))
    start_sample = _to_int(_pick(q, "start_sample")) if _pick(q, "start_sample") is not None else b.get("start_sample")
    end_sample = _to_int(_pick(q, "end_sample")) if _pick(q, "end_sample") is not None else b.get("end_sample")
    sample_count = _to_int(_pick(q, "sample_count", "num_samples")) or b.get("sample_count")
    if sample_count is None and start_sample is not None and end_sample is not None:
        sample_count = max(0, end_sample - start_sample)
    duration_ms = _to_float(_pick(q, "duration_ms")) or b.get("duration_ms")
    if duration_ms is None and sample_count is not None:
        duration_ms = sample_count / fs_v * 1000.0
    latency_ms = _to_float(_pick(q, "latency_ms", "end_to_end_latency_ms", "total_latency_ms")) or b.get("latency_ms")
    within = _to_bool(_pick(q, "within_10s_sla", "within_target"))
    if within is None:
        within = b.get("within_target")
    if within is None and latency_ms is not None:
        within = latency_ms <= 10000.0
    return {
        "raw": q,
        "burst_id": burst_id,
        "capture_id": str(_pick(q, "capture_id", "source_id", "capture", default=b.get("source_id") or "")),
        "source_id": str(_pick(q, "source_id", default=b.get("source_id") or "")),
        "start_sample": start_sample,
        "end_sample": end_sample,
        "duration_ms": duration_ms,
        "sample_count": sample_count,
        "queue_entry_utc": _pick(q, "queue_entry_utc", "queue_entry_time", "queued_at", "queue_entry"),
        "status": str(_pick(q, "status", "state") or b.get("status") or "—"),
        "status_history": _as_list(q.get("status_history")),
        "latency_ms": latency_ms,
        "within_target": within,
    }


def _normalize_latency_from_stats(raw_stats: Any, bursts: Sequence[Dict[str, Any]],
                                  source_latency: Any = None) -> Dict[str, Any]:
    stats = _as_dict(raw_stats)
    src_lat = _as_dict(source_latency)
    metrics = _as_dict(stats.get("metrics") or src_lat.get("metrics"))
    target_ms = _to_float(_pick(stats, "target_ms")) or _to_float(_pick(src_lat, "target_ms")) or 10000.0

    def metric_value(*names: str) -> Optional[Dict[str, float]]:
        for name in names:
            m = metrics.get(name)
            if isinstance(m, dict):
                return m
            if m is not None:
                v = _to_float(m)
                if v is not None:
                    return {"mean_ms": v, "median_ms": v, "max_ms": v, "min_ms": v, "p95_ms": v, "count": None}
        return None

    end_to_end = metric_value(
        "capture_completion_to_triage_ms", "capture_to_triage_ms", "end_to_end_latency_ms",
        "queue_inclusive_latency_ms", "total_latency_ms",
    )
    arrival = metric_value("arrival_to_triage_ms")

    lat_vals = [b["latency_ms"] for b in bursts if b.get("latency_ms") is not None]
    avg_ms = _to_float(_pick(stats, "avg_ms", "mean_ms", "average_ms")) or _to_float(_pick(src_lat, "avg_ms", "mean_ms", "average_ms"))
    median_ms = _to_float(_pick(stats, "median_ms")) or _to_float(_pick(src_lat, "median_ms"))
    max_ms = _to_float(_pick(stats, "max_ms")) or _to_float(_pick(src_lat, "max_ms"))
    min_ms = _to_float(_pick(stats, "min_ms")) or _to_float(_pick(src_lat, "min_ms"))
    p95_ms = _to_float(_pick(stats, "p95_ms")) or _to_float(_pick(src_lat, "p95_ms"))
    if end_to_end:
        avg_ms = avg_ms if avg_ms is not None else _to_float(end_to_end.get("mean_ms"))
        median_ms = median_ms if median_ms is not None else _to_float(end_to_end.get("median_ms"))
        max_ms = max_ms if max_ms is not None else _to_float(end_to_end.get("max_ms"))
        min_ms = min_ms if min_ms is not None else _to_float(end_to_end.get("min_ms"))
        p95_ms = p95_ms if p95_ms is not None else _to_float(end_to_end.get("p95_ms"))
    total_bursts = _to_int(_pick(stats, "n_bursts", "total_bursts", "total")) or _to_int(_pick(src_lat, "total_bursts", "n_bursts", "total")) or len(bursts)
    meeting = _to_int(_pick(stats, "within_10s_count", "bursts_meeting_target", "within_target_count", "meeting_target"))
    if meeting is None:
        meeting = _to_int(_pick(src_lat, "bursts_meeting_target", "within_10s_count", "within_target_count", "meeting_target"))
    if meeting is None and lat_vals:
        meeting = sum(1 for v in lat_vals if v <= target_ms)
    if lat_vals:
        if avg_ms is None:
            avg_ms = sum(lat_vals) / len(lat_vals)
        if median_ms is None:
            s_vals = sorted(lat_vals)
            mid = len(s_vals) // 2
            median_ms = s_vals[mid] if len(s_vals) % 2 else (s_vals[mid - 1] + s_vals[mid]) / 2.0
        if max_ms is None:
            max_ms = max(lat_vals)
        if min_ms is None:
            min_ms = min(lat_vals)
        if p95_ms is None:
            s_vals = sorted(lat_vals)
            p95_ms = s_vals[min(len(s_vals) - 1, int(math.ceil(0.95 * len(s_vals))) - 1)]
        if not total_bursts:
            total_bursts = len(lat_vals)
        if meeting is None:
            meeting = sum(1 for v in lat_vals if v <= target_ms)
    all_ok = _to_bool(_pick(stats, "all_within_10s_sla", "all_within_target", "pass"))
    if all_ok is None:
        all_ok = _to_bool(_pick(src_lat, "all_within_10s_sla", "all_within_target", "pass"))
    if all_ok is None and meeting is not None and total_bursts:
        all_ok = (meeting == total_bursts)
    if not total_bursts and not lat_vals:
        status = "NOT TESTED"
    elif all_ok:
        status = "PASS"
    else:
        status = "FAIL"
    timing_ref = (
        _pick(stats, "timing_reference", "reference", "basis")
        or _pick(src_lat, "timing_reference", "reference", "basis")
        or "burst capture completion → triage availability (queue-inclusive)"
    )
    breakdown: List[Dict[str, Any]] = []
    metric_labels = {
        "detection_latency_ms": "Burst detection",
        "queue_wait_ms": "Queue wait",
        "dsp_latency_ms": "DSP / investigation",
        "model_latency_ms": "Model inference",
        "fusion_latency_ms": "Fusion",
        "symbol_rate_latency_ms": "Symbol-rate estimation",
        "triage_compute_ms": "Triage compute",
        "capture_completion_to_triage_ms": "Capture completion → triage",
        "arrival_to_triage_ms": "Burst arrival → triage",
    }
    for key, label in metric_labels.items():
        m = metrics.get(key)
        if isinstance(m, dict):
            breakdown.append({
                "key": key, "label": label,
                "mean_ms": _to_float(m.get("mean_ms")),
                "median_ms": _to_float(m.get("median_ms")),
                "max_ms": _to_float(m.get("max_ms")),
                "count": _to_int(m.get("count")),
            })
    return {
        "target_ms": target_ms,
        "target_s": target_ms / 1000.0,
        "avg_ms": avg_ms,
        "mean_ms": avg_ms,
        "median_ms": median_ms,
        "max_ms": max_ms,
        "min_ms": min_ms,
        "p95_ms": p95_ms,
        "bursts_meeting_target": meeting,
        "total_bursts": total_bursts,
        "pass": all_ok,
        "status": status,
        "timing_reference": str(timing_ref),
        "breakdown": breakdown,
        "arrival_stats": arrival,
        "raw": stats or src_lat,
    }


def _normalize_source(raw_s: Dict[str, Any], idx: int, artifact: Dict[str, Any]) -> Dict[str, Any]:
    s = _as_dict(raw_s)
    source_id = str(_pick(s, "source_id", "id", "capture_id", "name", default=f"source_{idx + 1}"))
    classification = _classify_source(_pick(s, "classification", "source_type", "type", "category"), s)
    is_synthetic = bool(_to_bool(_pick(s, "is_synthetic")) or classification == "SYNTHETIC TEST CAPTURE")
    is_live = bool(_to_bool(_pick(s, "is_live_rf", "is_live")) or classification == "LIVE SDR")
    slot = _pick(s, "transmission_slot", "slot", "role", "transmission")
    slot = str(slot).strip().upper() if slot is not None else None
    if slot not in {"A", "B", "C"}:
        slot = None
    provenance = _as_dict(_pick(s, "provenance", "source_provenance", "recording"))
    input_info = _as_dict(_pick(s, "input", "capture", "input_info"))
    status = _as_dict(_pick(s, "status", "run_status"))
    if isinstance(status, str):
        status = {"state": status}
    streaming = _as_dict(_pick(s, "streaming", "stream"))
    signal_blk = _as_dict(_pick(s, "signal", "signal_preview"))
    summary = _as_dict(_pick(s, "summary", "stats", "metrics"))

    fs = _to_float(_pick(input_info, "sample_rate_hz", "sample_rate", "fs")) or _to_float(_pick(s, "sample_rate_hz")) or _to_float(provenance.get("sample_rate_hz"))
    cfo = _to_float(_pick(input_info, "center_freq_hz", "center_frequency_hz", "center_freq")) or _to_float(_pick(s, "center_freq_hz")) or _to_float(provenance.get("center_freq_hz"))
    samples = _to_int(_pick(input_info, "samples", "sample_count", "num_samples")) or _to_int(s.get("samples"))
    duration_s = _to_float(_pick(input_info, "duration_s", "duration")) or _to_float(s.get("duration_s")) or _to_float(provenance.get("duration_s"))
    file_path = _pick(input_info, "file", "path", "filename") or _pick(provenance, "local_file", "file") or _pick(s, "path", "file")

    waveform, power = _normalize_waveform(signal_blk, fs, input_info)

    raw_bursts = _as_list(_pick(s, "bursts", "burst_results", "detections"))
    bursts: List[Dict[str, Any]] = []
    for bi, rb in enumerate(raw_bursts):
        if isinstance(rb, dict):
            bursts.append(_normalize_r1_burst(rb, bi, source_id, fs))
    raw_queue = _as_list(_pick(s, "queue_rows", "queue", "processing_queue"))
    if raw_queue:
        queue_rows = [
            _normalize_queue_row(rq, bursts[qi] if qi < len(bursts) else None, fs)
            for qi, rq in enumerate(raw_queue)
            if isinstance(rq, dict)
        ]
    else:
        # Derive queue rows from bursts' embedded queue/status/timing fields
        queue_rows = []
        for b in bursts:
            q = dict(b.get("queue") or {})
            if not q:
                q = {
                    "burst_id": b.get("burst_id"),
                    "capture_id": source_id,
                    "source_id": source_id,
                    "start_sample": b.get("start_sample"),
                    "end_sample": b.get("end_sample"),
                    "duration_ms": b.get("duration_ms"),
                    "sample_count": b.get("sample_count"),
                    "queue_entry_utc": b.get("queue_entry_utc"),
                    "status": b.get("status"),
                    "latency_ms": b.get("latency_ms"),
                    "within_10s_sla": b.get("within_target"),
                }
            queue_rows.append(_normalize_queue_row(q, b, fs))

    # Attach matching queue row to each burst
    q_by_id = {q["burst_id"]: q for q in queue_rows if q.get("burst_id")}
    for b in bursts:
        q = q_by_id.get(b.get("burst_id"))
        if q:
            b["queue_row"] = q
            if b.get("queue_entry_utc") is None:
                b["queue_entry_utc"] = q.get("queue_entry_utc")
            if b.get("latency_ms") is None:
                b["latency_ms"] = q.get("latency_ms")
            if b.get("within_target") is None:
                b["within_target"] = q.get("within_target")

    # Burst regions (prefer explicit signal.burst_regions, else from bursts)
    regions_raw = _as_list(_pick(signal_blk, "burst_regions", "bursts"))
    regions: List[Dict[str, Any]] = []
    for i, r in enumerate(regions_raw):
        if not isinstance(r, dict):
            continue
        start_ms = _to_float(_pick(r, "start_ms", "start_time_ms"))
        end_ms = _to_float(_pick(r, "end_ms", "end_time_ms"))
        if start_ms is None and _pick(r, "start_sample") is not None and fs:
            start_ms = (_to_float(r.get("start_sample")) or 0.0) / fs * 1000.0
        if end_ms is None and _pick(r, "end_sample") is not None and fs:
            end_ms = (_to_float(r.get("end_sample")) or 0.0) / fs * 1000.0
        regions.append({
            "burst_id": str(_pick(r, "burst_id", "id", default=f"B{i + 1}")),
            "start_ms": start_ms,
            "end_ms": end_ms,
            "duration_ms": _to_float(_pick(r, "duration_ms")) or ((end_ms - start_ms) if start_ms is not None and end_ms is not None else None),
            "estimated_snr_db": _to_float(_pick(r, "estimated_snr_db", "snr_db")),
            "raw": r,
        })
    if not regions and bursts:
        for i, b in enumerate(bursts):
            if b.get("start_ms") is not None and b.get("end_ms") is not None:
                regions.append({
                    "burst_id": b["burst_id"], "start_ms": b["start_ms"], "end_ms": b["end_ms"],
                    "duration_ms": b.get("duration_ms"), "estimated_snr_db": b.get("triage", {}).get("snr_db"),
                })

    source_latency = _as_dict(_pick(s, "latency", "latency_stats", "timing"))
    latency = _normalize_latency_from_stats(None, bursts, source_latency)
    if latency["status"] == "NOT TESTED" and summary:
        # Try summary fields
        lat = _normalize_latency_from_stats(summary, bursts, None)
        if lat["status"] != "NOT TESTED":
            latency = lat
    if latency["status"] == "NOT TESTED" and summary:
        if summary.get("all_within_10s_sla") is not None or summary.get("mean_latency_ms") is not None:
            lat = _normalize_latency_from_stats({
                "n_bursts": summary.get("bursts_triaged") or summary.get("bursts_detected"),
                "within_10s_count": summary.get("bursts_within_10s_sla"),
                "all_within_10s_sla": summary.get("all_within_10s_sla"),
                "avg_ms": summary.get("mean_latency_ms"),
                "median_ms": summary.get("median_latency_ms"),
                "max_ms": summary.get("max_latency_ms"),
            }, bursts)
            latency = lat

    triage_cards = _as_list(_pick(s, "triage_cards"))
    return {
        "raw": s,
        "index": idx,
        "source_id": source_id,
        "slot": slot or (chr(65 + idx) if idx < 26 else str(idx + 1)),
        "label": str(_pick(s, "label", "name", "description", default=source_id)),
        "description": str(_pick(s, "description", "notes", default="") or ""),
        "classification": classification,
        "source_type": str(_pick(s, "source_type", "kind", default=classification)),
        "source_kind": _classify_source_kind(classification, file_path),
        "is_live": is_live,
        "is_synthetic": is_synthetic,
        "is_real_ota": (not is_synthetic) and (classification in R1_REAL_CLASSIFICATIONS),
        "is_complete": str(status.get("state", "")).upper() == "COMPLETE" or bool(bursts),
        "status_state": str(_pick(status, "state", default="COMPLETE" if bursts else "UNKNOWN")),
        "status_message": _pick(status, "message", "error"),
        "provenance": provenance,
        "input": {
            "file": file_path,
            "format": _pick(input_info, "format", default=None),
            "sha256": _pick(input_info, "sha256") or provenance.get("sha256"),
            "sample_rate_hz": fs,
            "center_freq_hz": cfo,
            "samples": samples,
            "duration_s": duration_s,
        },
        "streaming": streaming,
        "signal": signal_blk,
        "waveform": waveform,
        "power": power,
        "burst_regions": regions,
        "bursts": bursts,
        "queue_rows": queue_rows,
        "triage_cards": triage_cards,
        "summary": summary,
        "latency": latency,
        "live": _as_dict(_pick(s, "live", "live_reception", "sdr")),
    }


def load_r1(base_dir: Optional[Any] = None) -> Dict[str, Any]:
    """Loads and normalizes outputs/mentor_demo/r1_measurements.json."""
    paths = artifact_paths(base_dir)
    raw, error = _read_json(paths["r1"])
    out: Dict[str, Any] = {
        "present": False,
        "path": str(paths["r1"]),
        "rel_path": relpath(paths["r1"]),
        "raw": None,
        "error": error,
        "generated_at_utc": None,
        "run_id": None,
        "sources": [],
        "real_sources": [],
        "synthetic_source": None,
        "synthetic_reference": None,
        "all_sources": [],
        "latency": _normalize_latency_from_stats(None, []),
        "live_reception": {},
        "live_established": False,
        "environment": {},
        "limitations": [],
        "artifacts": {},
        "transmission_slots": {},
        "source_index": [],
        "raw_requirements": {},
        "waveform_png": None,
    }
    if not isinstance(raw, dict):
        if error:
            out["error"] = error
        return out
    out["present"] = True
    out["raw"] = raw
    out["error"] = None
    out["schema_version"] = raw.get("schema_version")
    out["run_id"] = raw.get("run_id")
    out["generated_at_utc"] = raw.get("generated_at_utc") or raw.get("generated_utc") or raw.get("generated_at")
    out["environment"] = _as_dict(raw.get("environment"))
    out["live_reception"] = _as_dict(raw.get("live_reception"))
    out["limitations"] = _as_list(raw.get("limitations"))
    out["artifacts"] = _as_dict(raw.get("artifacts"))
    out["transmission_slots"] = _as_dict(raw.get("transmission_slots"))
    out["source_index"] = _as_list(raw.get("source_index"))
    out["raw_requirements"] = _normalize_req_map(raw.get("requirements"))

    # Real sources
    raw_sources = _as_list(raw.get("sources"))
    if not raw_sources:
        # Fallback: maybe keyed map or nested "transmissions"
        alt = _pick(raw, "transmissions", "real_sources", "recorded_sources")
        if isinstance(alt, list):
            raw_sources = alt
        elif isinstance(alt, dict):
            raw_sources = []
            for k, v in alt.items():
                if isinstance(v, dict):
                    v = dict(v)
                    v.setdefault("source_id", str(k))
                    raw_sources.append(v)
    sources = [_normalize_source(s, i, raw) for i, s in enumerate(raw_sources) if isinstance(s, dict)]
    # Fill slots from transmission_slots map or index
    slot_map = out["transmission_slots"]
    for i, s in enumerate(sources):
        if not s.get("slot") or s["slot"] not in {"A", "B", "C"}:
            s["slot"] = chr(65 + i) if i < 26 else str(i + 1)
    if slot_map:
        for slot, sid in slot_map.items():
            for s in sources:
                if str(sid) == s["source_id"] and str(slot).upper() in {"A", "B", "C"}:
                    s["slot"] = str(slot).upper()
    out["sources"] = sources
    out["real_sources"] = [s for s in sources if not s.get("is_synthetic")]

    # Genuine live RF captures (separate from the recorded A/B/C transmissions).
    # These come from `live_transmissions` and are labelled LIVE SDR; they are
    # never mixed into the recorded-OTA A/B/C comparison, but are exposed for
    # evidence viewing and for R1.4 (three distinct live RF transmissions).
    live_sources: List[Dict[str, Any]] = []
    for i, ls_raw in enumerate(_as_list(raw.get("live_transmissions"))):
        if not isinstance(ls_raw, dict):
            continue
        ls = _normalize_source(ls_raw, i, raw)
        ls["is_live"] = True
        ls["is_synthetic"] = False
        ls["is_real_ota"] = False
        live_slot = str(ls_raw.get("transmission_slot") or "").strip().upper()
        ls["slot"] = live_slot if live_slot else f"L{i + 1}"
        live_sources.append(ls)
    out["live_sources"] = live_sources
    out["live_transmissions"] = live_sources

    synthetic_raw = raw.get("synthetic_reference")
    if isinstance(synthetic_raw, dict):
        synth = _normalize_source(synthetic_raw, 0, raw)
        synth["slot"] = "SYNTH"
        synth["is_synthetic"] = True
        synth["is_real_ota"] = False
        out["synthetic_source"] = synth
        out["synthetic_reference"] = synth
    out["all_sources"] = out["real_sources"] + live_sources + ([out["synthetic_source"]] if out["synthetic_source"] else [])

    # Collect all bursts for overall latency
    all_bursts: List[Dict[str, Any]] = []
    for s in out["real_sources"]:
        all_bursts.extend(s.get("bursts", []))
    out["bursts"] = all_bursts

    # Authoritative top-level latency stats
    top_latency_raw = raw.get("latency_stats") or raw.get("latency") or {}
    latency = _normalize_latency_from_stats(top_latency_raw, all_bursts)
    if latency["status"] == "NOT TESTED":
        # Aggregate from sources
        all_lat = [b["latency_ms"] for b in all_bursts if b.get("latency_ms") is not None]
        if all_lat:
            latency = _normalize_latency_from_stats(None, all_bursts)
    out["latency"] = latency

    live = out["live_reception"]
    live_established = bool(
        live.get("official_live_reception_demonstrated")
        or live.get("live_reception_demonstrated")
        or any(s.get("is_live") and s.get("is_complete") for s in sources)
    )
    out["live_established"] = live_established
    out["live_status"] = str(live.get("status") or ("LIVE" if live_established else "NOT ESTABLISHED"))

    wp = paths["dir"] / "r1_waveforms.png"
    if wp.is_file():
        out["waveform_png"] = relpath(wp)
    else:
        art = out["artifacts"]
        for key in ("waveform_png", "waveform_image", "waveforms_png"):
            if art.get(key):
                cand = resolve_path(art[key])
                if cand and cand.is_file():
                    out["waveform_png"] = relpath(cand)
                    break
    return out


def normalize_r1_source(raw_source: Any, index: int = 0,
                        artifact: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Public wrapper: normalizes a source dict returned by a live R1 engine run."""
    if not isinstance(raw_source, dict):
        return None
    src = _normalize_source(raw_source, index, artifact or {})
    return src


def _artifact_source_option(src: Dict[str, Any]) -> Dict[str, Any]:
    slot = src.get("slot")
    return {
        "source_id": src.get("source_id"),
        "label": src.get("label") or src.get("source_id"),
        "path": src.get("input", {}).get("file") or src.get("provenance", {}).get("local_file"),
        "slot": slot if slot in {"A", "B", "C"} else None,
        "classification": src.get("classification", "UNKNOWN"),
        "source_type": src.get("source_type", ""),
        "is_synthetic": bool(src.get("is_synthetic")),
        "is_real_ota": bool(src.get("is_real_ota")),
        "is_live": bool(src.get("is_live")),
        "metadata": {
            "sample_rate_hz": src.get("input", {}).get("sample_rate_hz"),
            "center_freq_hz": src.get("input", {}).get("center_freq_hz"),
            "duration_s": src.get("input", {}).get("duration_s"),
            "samples": src.get("input", {}).get("samples"),
        },
        "provenance": src.get("provenance", {}),
        "description": src.get("description", ""),
        "source": src,
        "origin": "artifact",
    }


def r1_options_for_category(category: str, r1: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
    """Builds capture selector options for an R1 source type (artifact-aware)."""
    cat = str(category or "").upper()
    r1 = r1 or {}
    options: List[Dict[str, Any]] = []
    seen_ids: set = set()
    seen_paths: set = set()

    def add(opt: Dict[str, Any]) -> None:
        sid = str(opt.get("source_id") or "")
        p = opt.get("path")
        try:
            rp = str(resolve_path(p).resolve()) if p else ""
        except Exception:
            rp = str(p or "")
        if sid and sid in seen_ids:
            return
        if rp and rp in seen_paths:
            return
        if sid:
            seen_ids.add(sid)
        if rp:
            seen_paths.add(rp)
        options.append(opt)

    if "LIVE" in cat:
        # Genuine live RF captures from the artifact are viewable evidence; selecting
        # one shows the real live acquisition/triage. A generic "new live capture"
        # option is added by the R1 view when no artifact live sources exist.
        for src in r1.get("live_sources", []) or []:
            if "LIVE" not in str(src.get("classification", "")).upper():
                continue
            opt = _artifact_source_option(src)
            opt["slot"] = src.get("slot")
            opt["is_live"] = True
            opt["is_real_ota"] = False
            opt["classification"] = "LIVE SDR"
            opt["source_type"] = "LIVE SDR"
            add(opt)
        return options
    if "SYNTH" in cat:
        synth = r1.get("synthetic_source")
        if synth:
            add(_artifact_source_option(synth))
        for c in discover_capture_files(cat):
            add({
                "source_id": c.get("source_id"),
                "label": c.get("label"),
                "path": c.get("path"),
                "slot": None,
                "classification": "SYNTHETIC TEST CAPTURE",
                "source_type": "SYNTHETIC TEST CAPTURE",
                "is_synthetic": True,
                "is_real_ota": False,
                "is_live": False,
                "metadata": {},
                "provenance": {},
                "origin": c.get("origin", "file"),
            })
        return options
    if "OTA" in cat or "RECORD" in cat:
        for src in r1.get("real_sources", []) or []:
            add(_artifact_source_option(src))
        for c in discover_ota_captures():
            add({
                "source_id": c.get("source_id"),
                "label": c.get("label"),
                "path": c.get("path"),
                "slot": c.get("slot"),
                "classification": "RECORDED OTA REPLAY",
                "source_type": "RECORDED OTA REPLAY",
                "is_synthetic": False,
                "is_real_ota": True,
                "is_live": False,
                "metadata": {
                    "sample_rate_hz": c.get("sample_rate_hz"),
                    "center_freq_hz": c.get("center_freq_hz"),
                    "duration_s": c.get("duration_s"),
                    "samples": c.get("samples"),
                },
                "provenance": c.get("provenance", {}),
                "origin": c.get("origin", "manifest"),
            })
        return options
    # IQ / WAV / SIGMF file categories
    for c in discover_capture_files(cat):
        cls = c.get("classification") or cat
        add({
            "source_id": c.get("source_id"),
            "label": c.get("label"),
            "path": c.get("path"),
            "slot": None,
            "classification": cls,
            "source_type": cat,
            "is_synthetic": bool(c.get("is_synthetic")) or "SYNTH" in str(cls).upper(),
            "is_real_ota": "SYNTH" not in str(cls).upper(),
            "is_live": False,
            "metadata": {},
            "provenance": {},
            "origin": c.get("origin", "file"),
        })
    return options


def r1_display_statuses(r1: Optional[Dict[str, Any]], book: Optional[Dict[str, Any]] = None) -> Dict[str, str]:
    """Statuses shown in the R1 view.

    requirements.json is authoritative when present.  Without it, conservative
    statuses are derived from the actual R1 artifact data.  R1.4 is always
    clamped to honest PARTIAL unless live RF reception is established.
    """
    derived = r1_derived_statuses(r1)
    by_id = (book or {}).get("by_id") or {}
    source = (book or {}).get("source")
    statuses: Dict[str, str] = {}
    for rid in ("R1.1", "R1.2", "R1.3", "R1.4"):
        req = by_id.get(rid)
        if source == "requirements.json" and req:
            statuses[rid] = normalize_status(req.get("status"))
        else:
            statuses[rid] = derived.get(rid, "NOT TESTED")
    live_ok = bool((r1 or {}).get("live_established"))
    if statuses.get("R1.4") == "VERIFIED" and not live_ok:
        statuses["R1.4"] = "PARTIAL"
    return statuses


def r1_derived_statuses(r1: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """Conservative, data-derived R1 statuses used only when requirements.json is absent."""
    if not r1 or not r1.get("present"):
        return {rid: "NOT TESTED" for rid in ("R1.1", "R1.2", "R1.3", "R1.4")}
    real = r1.get("real_sources") or []
    bursts = [b for s in real for b in s.get("bursts", [])]
    queue_rows = [q for s in real for q in s.get("queue_rows", [])]
    complete_real = [s for s in real if s.get("is_complete")]
    statuses: Dict[str, str] = {}
    # R1.1 ingestion / provenance
    if not real:
        statuses["R1.1"] = "NOT TESTED"
    elif len(complete_real) >= 1 and any(s.get("input", {}).get("sha256") or s.get("provenance", {}).get("sha256") for s in complete_real):
        statuses["R1.1"] = "VERIFIED"
    elif complete_real:
        statuses["R1.1"] = "PARTIAL"
    else:
        statuses["R1.1"] = "FAILED"
    # R1.2 auto detection + queue
    if not bursts:
        statuses["R1.2"] = "NOT TESTED" if not real else "FAILED"
    elif queue_rows and all(b.get("start_sample") is not None for b in bursts):
        statuses["R1.2"] = "VERIFIED"
    else:
        statuses["R1.2"] = "PARTIAL"
    # R1.3 triage within 10s with four estimates
    triaged = [b for b in bursts if b.get("triage", {}).get("modulation")]
    if not triaged:
        statuses["R1.3"] = "NOT TESTED" if not real else "FAILED"
    else:
        complete_est = [
            b for b in triaged
            if b["triage"].get("modulation") is not None
            and b["triage"].get("baud_hz") is not None
            and b["triage"].get("cfo_hz") is not None
            and b["triage"].get("snr_db") is not None
        ]
        within = [b for b in complete_est if b.get("within_target")]
        if complete_est and len(within) == len(triaged):
            statuses["R1.3"] = "VERIFIED"
        elif within:
            statuses["R1.3"] = "PARTIAL"
        else:
            statuses["R1.3"] = "FAILED"
    # R1.4 honest: live RF required for VERIFIED
    live_ok = bool(r1.get("live_established"))
    distinct_real = len(real)
    if live_ok and distinct_real >= 3:
        statuses["R1.4"] = "VERIFIED"
    elif distinct_real >= 3:
        statuses["R1.4"] = "PARTIAL"
    elif distinct_real > 0 or r1.get("present"):
        statuses["R1.4"] = "FAILED"
    else:
        statuses["R1.4"] = "NOT TESTED"
    return statuses


# ---------------------------------------------------------------------------
# R2 normalization
# ---------------------------------------------------------------------------

def _first_dict(*candidates: Any) -> Dict[str, Any]:
    for c in candidates:
        if isinstance(c, dict) and c:
            return c
    return {}


def _extract_accuracy_curve(classification: Dict[str, Any], raw: Dict[str, Any]) -> List[Dict[str, Any]]:
    sources = [classification, raw]
    raw_curve = None
    for src in sources:
        for key in (
            "by_snr", "accuracy_vs_snr", "accuracy_by_snr", "acc_vs_snr", "accuracy_curve",
            "classification_accuracy_vs_snr", "accuracy_at_snr", "snr_curve",
            "accuracy_vs_snr_db", "accuracy_snr",
        ):
            if key in src and src[key] is not None:
                raw_curve = src[key]
                break
        if raw_curve is not None:
            break
    if raw_curve is None:
        return []

    def model_key(key: Any) -> Optional[str]:
        k = str(key).lower().replace("-", "_").replace(" ", "_")
        # Counts are integers, not percentages: `resnet1d_top1_correct: 46`
        # must never be plotted as 46%.  Only *_pct / accuracy fields feed the curve.
        if "correct" in k or k.endswith("_count"):
            return None
        if "top3" in k or "top_3" in k or "top_5" in k or k in {"n", "count", "evaluated", "total", "snr_db", "snr", "snr_level"}:
            return None
        if "fusion" in k or "ensemble" in k or "combined" in k or k in {"final", "fusion_model"}:
            return "fusion"
        if "1d" in k or "resnet" in k or "one_d" in k:
            return "1d"
        if "2d" in k or "cnn" in k or "spectrogram" in k or "two_d" in k:
            return "2d"
        if k in {"model_1", "model1"}:
            return "1d"
        if k in {"model_2", "model2"}:
            return "2d"
        return None

    def model_value(val: Any) -> Optional[float]:
        if isinstance(val, dict):
            for k in ("accuracy_pct", "accuracy", "acc", "rate", "top1", "top_1", "top1_accuracy", "mean"):
                if k in val:
                    return _to_percent(val[k])
            return None
        return _to_percent(val)

    rows: List[Dict[str, Any]] = []
    if isinstance(raw_curve, dict):
        # Parallel arrays shape
        if any(k.lower() in {"snr", "snr_db", "snr_levels", "snr_values", "snrs"} for k in raw_curve.keys()):
            snr_vals = None
            for k in raw_curve:
                if k.lower() in {"snr", "snr_db", "snr_levels", "snr_values", "snrs"}:
                    snr_vals = raw_curve[k]
                    break
            snr_vals = _as_list(snr_vals)
            series_cols: Dict[str, List[Any]] = {}
            for k, v in raw_curve.items():
                mk = model_key(k)
                if mk and isinstance(v, list):
                    series_cols[mk] = v
            for i, snr in enumerate(snr_vals):
                sv = _to_float(snr)
                if sv is None:
                    continue
                row = {"snr_db": sv}
                for mk in ("1d", "2d", "fusion"):
                    arr = series_cols.get(mk, [])
                    row[mk] = model_value(arr[i]) if i < len(arr) else None
                rows.append(row)
        else:
            # Mapping SNR -> model dict
            for snr_key, val in raw_curve.items():
                sv = _to_float(snr_key)
                if sv is None:
                    continue
                row = {"snr_db": sv}
                if isinstance(val, dict):
                    for k, v in val.items():
                        mk = model_key(k)
                        if mk and row.get(mk) is None:
                            row[mk] = model_value(v)
                    # flat shape {"accuracy": x} means single overall series
                    if row.get("1d") is None and row.get("2d") is None and row.get("fusion") is None:
                        row["fusion"] = model_value(val)
                else:
                    row["fusion"] = model_value(val)
                rows.append(row)
    elif isinstance(raw_curve, list):
        for item in raw_curve:
            if not isinstance(item, dict):
                continue
            sv = _to_float(_pick(item, "snr_db", "snr", "snr_level", "snr_db_level", "x"))
            if sv is None:
                continue
            row = {"snr_db": sv}
            for k, v in item.items():
                mk = model_key(k)
                if mk and row.get(mk) is None:
                    row[mk] = model_value(v)
            # Nested "models": {...}
            if isinstance(item.get("models"), dict):
                for k, v in item["models"].items():
                    mk = model_key(k)
                    if mk and row.get(mk) is None:
                        row[mk] = model_value(v)
            rows.append(row)
    # De-dup / sort
    rows.sort(key=lambda r: r["snr_db"])
    return rows


def _find_accuracy_at_10(classification: Dict[str, Any], raw: Dict[str, Any],
                         curve: List[Dict[str, Any]], captures: List[Dict[str, Any]]) -> Dict[str, Any]:
    target = 90.0
    raw_acc = None
    for src in (classification, raw):
        for key in (
            "snr_ge_10", "accuracy_at_10", "accuracy_at_10db", "accuracy_ge_10", "accuracy_ge_10db",
            "accuracy_snr_ge_10", "accuracy_gte_10", "accuracy_at_least_10", "high_snr_accuracy",
            "accuracy_at_snr_ge_10", "snr_ge_10_accuracy", "accuracy_at_10_db", "accuracy_10db",
        ):
            if src.get(key) is not None:
                raw_acc = src[key]
                break
        if raw_acc is not None:
            break
    out: Dict[str, Any] = {
        "correct": None, "evaluated": None, "accuracy_pct": None,
        "target_pct": target, "pass": None, "raw": raw_acc,
    }
    if isinstance(raw_acc, dict):
        # Possibly nested per-model dict
        nested = None
        for k in ("fusion", "top1", "top_1", "1d", "2d"):
            if isinstance(raw_acc.get(k), dict):
                nested = raw_acc[k]
                if k == "fusion":
                    break
        d = nested or raw_acc
        correct = _to_int(_pick(d, "correct", "correct_count", "corrects", "n_correct", "true_positives"))
        evaluated = _to_int(_pick(d, "evaluated", "evaluated_count", "total", "total_evaluated", "n", "count", "n_evaluated", "denominator"))
        acc = None
        for k in ("accuracy_pct", "accuracy", "acc", "rate", "top1_accuracy", "top_1_accuracy", "percent", "value"):
            if k in d:
                acc = _to_percent(d[k])
                if acc is not None:
                    break
        if acc is None and correct is not None and evaluated:
            acc = correct / evaluated * 100.0
        if correct is None and acc is not None and evaluated:
            correct = int(round(acc / 100.0 * evaluated))
        target_v = _to_percent(_pick(d, "target", "target_pct", "threshold"))
        if target_v is None:
            target_v = _to_percent(_pick(raw_acc, "target", "target_pct", "threshold", "target_accuracy_pct"))
        target_v = target_v or target
        passed = _to_bool(_pick(d, "pass", "passed", "target_met", "meets_target", "success", "status"))
        if passed is None:
            passed = _to_bool(_pick(raw_acc, "pass", "passed", "target_met", "meets_target", "success", "status"))
        out.update({"correct": correct, "evaluated": evaluated, "accuracy_pct": acc,
                    "target_pct": target_v if target_v else target, "pass": passed, "model": "Fusion"})
        if out["pass"] is None and acc is not None:
            out["pass"] = acc >= (out["target_pct"] or target)
    elif raw_acc is not None and not isinstance(raw_acc, (list,)):
        acc = _to_percent(raw_acc)
        if acc is not None:
            out["accuracy_pct"] = acc
            out["pass"] = acc >= target

    if out["accuracy_pct"] is None and curve:
        # Derive from per-SNR curve rows when they carry counts.
        correct_sum = 0
        evaluated_sum = 0
        acc_weighted = []
        for row in curve:
            if row.get("snr_db", 0) < 10:
                continue
            c = _to_int(_pick(row, "correct", "correct_count", "n_correct"))
            e = _to_int(_pick(row, "evaluated", "evaluated_count", "total", "n"))
            if c is not None and e:
                correct_sum += c
                evaluated_sum += e
            elif row.get("fusion") is not None:
                acc_weighted.append((row["fusion"], _to_int(_pick(row, "evaluated", "total", "n"))))
        if evaluated_sum:
            out["correct"] = correct_sum
            out["evaluated"] = evaluated_sum
            out["accuracy_pct"] = correct_sum / evaluated_sum * 100.0
            out["pass"] = out["accuracy_pct"] >= target
        elif acc_weighted:
            out["accuracy_pct"] = sum(a for a, _ in acc_weighted) / len(acc_weighted)
            out["pass"] = out["accuracy_pct"] >= target
            out["derived_from_curve"] = True

    if out["accuracy_pct"] is None and captures:
        hi = [c for c in captures if (c.get("snr_db") or -999) >= 10 and c.get("correct") is not None]
        if hi:
            correct = sum(1 for c in hi if c.get("correct"))
            out["correct"] = correct
            out["evaluated"] = len(hi)
            out["accuracy_pct"] = correct / len(hi) * 100.0
            out["pass"] = out["accuracy_pct"] >= target
            out["derived_from_captures"] = True
    return out


def _extract_per_mod_accuracy(classification: Dict[str, Any], raw: Dict[str, Any]) -> List[Dict[str, Any]]:
    block = None
    for src in (classification, raw):
        for key in ("by_modulation", "per_modulation_accuracy", "per_mod_accuracy", "accuracy_per_modulation", "per_modulation", "per_mod"):
            if src.get(key) is not None:
                block = src[key]
                break
        if block is not None:
            break
    rows: List[Dict[str, Any]] = []
    if isinstance(block, dict):
        for mod, val in block.items():
            if isinstance(val, dict):
                acc = None
                for k in ("fusion_top1_pct", "fusion_top1_accuracy", "top1_pct", "accuracy_pct", "accuracy", "acc", "rate", "top1_accuracy"):
                    if k in val:
                        acc = _to_percent(val[k])
                        if acc is not None:
                            break
                rows.append({
                    "modulation": str(mod),
                    "accuracy_pct": acc,
                    "1d_pct": _to_percent(_pick(val, "resnet1d_top1_pct", "resnet_1d_top1_pct", "1d_top1_pct")),
                    "2d_pct": _to_percent(_pick(val, "spectrogram_cnn_top1_pct", "cnn_2d_top1_pct", "2d_top1_pct")),
                    "correct": _to_int(_pick(val, "fusion_correct", "correct", "correct_count")),
                    "evaluated": _to_int(_pick(val, "evaluated", "total", "count", "n")),
                })
            else:
                rows.append({"modulation": str(mod), "accuracy_pct": _to_percent(val), "correct": None, "evaluated": None})
    elif isinstance(block, list):
        for item in block:
            if isinstance(item, dict):
                rows.append({
                    "modulation": str(_pick(item, "modulation", "mod", "name", "class", default="—")),
                    "accuracy_pct": _to_percent(_pick(item, "accuracy_pct", "accuracy", "acc", "rate", "top1_accuracy")),
                    "correct": _to_int(_pick(item, "correct", "correct_count")),
                    "evaluated": _to_int(_pick(item, "evaluated", "total", "count", "n")),
                })
    return rows


def _extract_confusion(classification: Dict[str, Any], raw: Dict[str, Any]) -> Dict[str, Any]:
    block = None
    for src in (classification, raw):
        for key in ("confusion_matrix", "confusion", "confusion_mat"):
            if src.get(key) is not None:
                block = src[key]
                break
        if block is not None:
            break
    labels: List[str] = []
    matrix_raw = None
    normalized = None
    if isinstance(block, dict):
        labels = [str(x) for x in _as_list(_pick(block, "labels", "classes", "class_names", "modulations"))]
        matrix_raw = _pick(block, "matrix", "counts", "values", "confusion_matrix")
        normalized = _pick(block, "normalized_pct", "normalized", "row_normalized", "normalized_matrix")
    elif isinstance(block, list):
        matrix_raw = block
        for src in (classification, raw):
            labels = [str(x) for x in _as_list(_pick(src, "labels", "classes", "modulations", "class_names"))]
            if labels:
                break
    if not isinstance(matrix_raw, list) or not matrix_raw:
        return {"labels": [], "matrix": [], "normalized": [], "raw": block}
    matrix: List[List[float]] = []
    for row in matrix_raw:
        if isinstance(row, (list, tuple)):
            matrix.append([_to_float(v) or 0.0 for v in row])
        elif isinstance(row, dict):
            # {"actual": "QPSK", "predicted": "QPSK", "count": 12}
            pass
    if not matrix:
        return {"labels": [], "matrix": [], "normalized": [], "raw": block}
    n = len(matrix)
    if not labels:
        for src in (classification, raw):
            labels = [str(x) for x in _as_list(_pick(src, "labels", "classes", "modulations", "class_names"))]
            if labels:
                break
    if not labels:
        labels = [f"Class {i + 1}" for i in range(n)]
    if normalized is not None:
        norm = [[_to_float(v) or 0.0 for v in row] for row in normalized if isinstance(row, (list, tuple))]
    else:
        # Row-normalize; detect whether values already look normalized
        max_val = max([max(row) for row in matrix] or [0.0])
        if max_val <= 1.0:
            norm = [list(row) for row in matrix]
        else:
            norm = []
            for row in matrix:
                total = sum(row)
                norm.append([(v / total) if total else 0.0 for v in row])
    return {"labels": labels[:n], "matrix": matrix, "normalized": norm, "raw": block}


def _extract_recovery_rows(recovery: Dict[str, Any], raw: Dict[str, Any],
                           captures: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    block = None
    candidate_keys = (
        "snr_ge_12", "snr_ge_12_db", "at_12_db",
        "per_modulation_at_12", "per_modulation_crc_at_12", "per_modulation_at_12db",
        "per_modulation_snr_ge_12", "per_modulation_recovery", "per_modulation_crc",
        "per_modulation", "per_mod", "per_modulation_crc_pass",
        "crc_per_modulation", "recovery_per_modulation",
    )
    for src in (recovery, raw):
        for key in candidate_keys:
            if src.get(key) is not None:
                block = src[key]
                break
        if block is not None:
            break
    rows: List[Dict[str, Any]] = []
    if isinstance(block, dict):
        items: List[Tuple[Optional[str], Any]] = []
        # Could be {mod: {...}} or {"at_12_db": {mod: {...}}} or {"rows": [...]}
        if any(k in block for k in ("rows", "items", "per_modulation", "data", "by_modulation", "by_modulation_top1")):
            inner = _pick(block, "by_modulation", "rows", "items", "per_modulation", "data")
            if isinstance(inner, list):
                items = [(None, x) for x in inner]
            elif isinstance(inner, dict):
                items = [(str(k), v) for k, v in inner.items()]
        elif isinstance(block.get("at_12_db"), dict):
            items = [(str(k), v) for k, v in block["at_12_db"].items()]
        else:
            # Flat dict; detect whether values are dicts (per mod) or a single row
            if block and all(isinstance(v, dict) for v in block.values()):
                items = [(str(k), v) for k, v in block.items()]
        for mod_key, val in items:
            if not isinstance(val, dict):
                continue
            rows.append(_normalize_recovery_row(val, fallback_mod=mod_key))
    elif isinstance(block, list):
        for item in block:
            if isinstance(item, dict):
                rows.append(_normalize_recovery_row(item))
    if not rows and captures:
        # Derive per-mod CRC at SNR >= 12 from per-capture rows
        grouped: Dict[str, List[Dict[str, Any]]] = {}
        for c in captures:
            if c.get("snr_db") is None or c["snr_db"] < 12:
                continue
            mod = c.get("modulation") or c.get("reference_modulation")
            if not mod:
                continue
            grouped.setdefault(str(mod), []).append(c)
        for mod in sorted(grouped):
            grp = grouped[mod]
            total = len(grp)
            passed = sum(1 for c in grp if c.get("crc_pass") is True)
            fnf = sum(1 for c in grp if c.get("frame_not_found") is True)
            failed = total - passed
            payload = sum(1 for c in grp if c.get("payload_exact") is True)
            rows.append({
                "modulation": mod,
                "total": total,
                "passed": passed,
                "failed": failed,
                "frame_not_found": fnf,
                "crc_rate": (passed / total * 100.0) if total else None,
                "payload_rate": (payload / total * 100.0) if total else None,
                "threshold": 80.0,
                "pass": (passed / total * 100.0) >= 80.0 if total else None,
                "derived_from_captures": True,
            })
    for r in rows:
        if r.get("crc_rate") is None and r.get("total"):
            r["crc_rate"] = (r.get("passed") or 0) / r["total"] * 100.0
        if r.get("payload_rate") is None and r.get("total") and r.get("payload_exact") is not None:
            r["payload_rate"] = r["payload_exact"] / r["total"] * 100.0
        if r.get("pass") is None and r.get("crc_rate") is not None:
            r["pass"] = r["crc_rate"] >= (r.get("threshold") or 80.0)
    return rows


def _normalize_recovery_row(val: Dict[str, Any], fallback_mod: Optional[str] = None) -> Dict[str, Any]:
    mod = _pick(val, "modulation", "mod", "name", "class", default=fallback_mod)
    total = _to_int(_pick(val, "total", "total_captures", "total_evaluated", "evaluated", "eligible", "n", "count", "captures"))
    passed = _to_int(_pick(val, "passed", "total_passed", "crc_passed", "crc_pass", "pass_count", "successes", "success", "crc_passes"))
    failed = _to_int(_pick(val, "failed", "crc_failed", "failures", "fail_count", "failed_count"))
    fnf = _to_int(_pick(val, "frame_not_found", "frame_not_found_count", "frame_not_found_n", "not_found", "no_frame", "missing", "missing_frames"))
    crc_rate = None
    for k in ("crc_rate", "crc_pass_rate", "crc_rate_pct", "overall_crc_rate_pct", "crc_pass_rate_pct", "crc_pass_percent", "pass_rate", "crc_percent", "crc_pass_pct"):
        if k in val:
            crc_rate = _to_percent(val[k])
            if crc_rate is not None:
                break
    payload_exact = _to_int(_pick(val, "payload_exact", "payload_exact_count", "payload_exact_successes", "payload_matches", "payload_passed"))
    payload_rate = None
    for k in ("payload_rate", "payload_exact_pct", "overall_payload_exact_pct", "payload_exact_rate", "payload_exact_rate_pct", "payload_exact_percent", "payload_match_rate"):
        if k in val:
            payload_rate = _to_percent(val[k])
            if payload_rate is not None:
                break
    threshold = None
    for k in ("threshold_pct", "threshold", "target_pct", "target", "crc_target"):
        if k in val:
            threshold = _to_percent(val[k])
            if threshold is not None:
                break
    threshold = threshold or 80.0
    if total is None:
        if passed is not None or failed is not None or fnf is not None:
            total = (passed or 0) + (failed or 0) + (fnf or 0)
    if total is not None:
        if passed is None and crc_rate is not None:
            passed = int(round(crc_rate / 100.0 * total))
        if passed is None:
            passed = 0
        if failed is None:
            failed = max(0, total - passed - (fnf or 0))
        if crc_rate is None:
            crc_rate = (passed / total * 100.0) if total else None
        if payload_rate is None and payload_exact is not None:
            payload_rate = payload_exact / total * 100.0 if total else None
        if payload_exact is None and payload_rate is not None:
            payload_exact = int(round(payload_rate / 100.0 * total))
        if payload_exact is None and payload_rate is not None:
            payload_exact = int(round(payload_rate / 100.0 * total))
    passed_flag = _to_bool(_pick(val, "pass", "passed_target", "target_met", "meets_target", "passed_threshold"))
    if passed_flag is None and crc_rate is not None:
        passed_flag = crc_rate >= threshold
    return {
        "raw": val,
        "modulation": str(mod or "—"),
        "total": total,
        "passed": passed,
        "failed": failed,
        "frame_not_found": fnf,
        "payload_exact": payload_exact,
        "payload_rate": payload_rate,
        "crc_rate": crc_rate,
        "threshold": threshold,
        "pass": passed_flag,
    }


def _extract_crc_curve(recovery: Dict[str, Any], raw: Dict[str, Any],
                       captures: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    block = None
    for src in (recovery, raw):
        for key in ("by_snr", "crc_vs_snr", "crc_rate_vs_snr", "crc_by_snr", "crc_pass_rate_vs_snr", "recovery_vs_snr", "crc_curve", "recovery_curve"):
            if src.get(key) is not None:
                block = src[key]
                break
        if block is not None:
            break
    rows: List[Dict[str, Any]] = []
    if isinstance(block, dict):
        if any(k.lower() in {"snr", "snr_db", "snr_levels", "snr_values"} for k in block):
            snr_vals = None
            for k in block:
                if k.lower() in {"snr", "snr_db", "snr_levels", "snr_values"}:
                    snr_vals = _as_list(block[k])
                    break
            rate_cols: Dict[str, List[Any]] = {}
            for k, v in block.items():
                kl = k.lower()
                if isinstance(v, list) and ("crc" in kl or "pass" in kl or "recovery" in kl or "payload" in kl or "total" in kl or "evaluated" in kl):
                    rate_cols[kl] = v
            for i, snr in enumerate(snr_vals or []):
                sv = _to_float(snr)
                if sv is None:
                    continue
                row = {"snr_db": sv}
                for k, arr in rate_cols.items():
                    if i < len(arr):
                        if "payload" in k:
                            row["payload_rate"] = _to_percent(arr[i])
                        elif "total" in k or "evaluated" in k or "count" in k:
                            row["total"] = _to_int(arr[i])
                        elif "pass" in k and "rate" not in k and "crc" not in k:
                            row["passed"] = _to_int(arr[i])
                        else:
                            row["crc_rate"] = _to_percent(arr[i])
                rows.append(row)
        else:
            for snr_key, val in block.items():
                sv = _to_float(snr_key)
                if sv is None:
                    continue
                row = {"snr_db": sv}
                if isinstance(val, dict):
                    row["crc_rate"] = _to_percent(_pick(val, "crc_rate", "crc_pass_rate", "crc_rate_pct", "rate", "crc", "pass_rate"))
                    row["payload_rate"] = _to_percent(_pick(val, "payload_rate", "payload_exact_pct", "payload_exact_rate", "payload_rate_pct"))
                    row["total"] = _to_int(_pick(val, "total", "evaluated", "n", "count"))
                    row["passed"] = _to_int(_pick(val, "passed", "crc_passed", "successes"))
                else:
                    row["crc_rate"] = _to_percent(val)
                rows.append(row)
    elif isinstance(block, list):
        for item in block:
            if not isinstance(item, dict):
                continue
            sv = _to_float(_pick(item, "snr_db", "snr", "snr_level", "x"))
            if sv is None:
                continue
            rows.append({
                "snr_db": sv,
                "crc_rate": _to_percent(_pick(item, "crc_rate", "crc_pass_rate", "crc_rate_pct", "rate", "recovery_rate", "pass_rate")),
                "payload_rate": _to_percent(_pick(item, "payload_rate", "payload_exact_pct", "payload_exact_rate", "payload_rate_pct")),
                "total": _to_int(_pick(item, "total", "evaluated", "n", "count")),
                "passed": _to_int(_pick(item, "passed", "crc_passed", "successes")),
            })
    if not rows and captures:
        grouped: Dict[float, List[Dict[str, Any]]] = {}
        for c in captures:
            if c.get("snr_db") is None:
                continue
            grouped.setdefault(float(c["snr_db"]), []).append(c)
        for snr in sorted(grouped):
            grp = grouped[snr]
            total = len(grp)
            passed = sum(1 for c in grp if c.get("crc_pass") is True)
            rows.append({
                "snr_db": snr,
                "crc_rate": (passed / total * 100.0) if total else None,
                "payload_rate": None,
                "total": total,
                "passed": passed,
                "derived_from_captures": True,
            })
    rows.sort(key=lambda r: r["snr_db"])
    return rows


def _capture_lookup(c: Dict[str, Any], *keys: str) -> Any:
    """Looks up keys on a capture row, including common nested containers."""
    for k in keys:
        if k in c and c[k] is not None:
            return c[k]
    for container in ("result", "recovery", "pipeline", "classification", "prediction", "top1", "top_k", "topk", "mode_a", "mode_b", "top1_only", "beam", "recovered", "blind_output", "output"):
        sub = c.get(container)
        if isinstance(sub, dict):
            for k in keys:
                if k in sub and sub[k] is not None:
                    return sub[k]
    return None


def _normalize_capture_row(r: Dict[str, Any], idx: int) -> Dict[str, Any]:
    c = _as_dict(r)
    ref = _as_dict(_pick(c, "reference", "ground_truth", "truth", "gt"))
    blind = _as_dict(_pick(c, "blind", "blind_output", "prediction", "classification", "analysis", "result", "pipeline"))
    capture_id = str(
        _pick(c, "capture_id", "anonymous_id", "anon_id", "public_id", "blind_id", "id", "capture", "file", "filename", default=f"CAP-{idx + 1:03d}")
    )
    anonymous_id = str(_pick(c, "anonymous_id", "anon_id", "public_id", "blind_id", "anonymous", default=capture_id))
    modulation = _pick(c, "modulation_gt", "true_modulation", "gt_modulation", "modulation", "reference_modulation", "modulation_label", "actual_modulation")
    if modulation is None:
        modulation = _pick(ref, "modulation", "mod", "label", "class")
    snr_db = _to_float(_pick(c, "snr_db", "snr", "snr_level", "snr_db_level"))
    if snr_db is None:
        snr_db = _to_float(_pick(ref, "snr_db", "snr"))
    predicted = _pick(c, "pred_fusion", "predicted_modulation", "prediction", "predicted", "top1_prediction", "fusion_prediction", "estimated_modulation", "predicted_class")
    if predicted is None:
        predicted = _pick(blind, "predicted_modulation", "prediction", "predicted", "modulation", "top1_prediction", "fusion_prediction", "predicted_class")
    correct = _to_bool(_pick(c, "mod_top1_correct", "correct", "top1_correct", "classification_correct", "is_correct"))
    if correct is None:
        correct = _to_bool(_pick(blind, "correct", "top1_correct", "is_correct"))
    if correct is None and predicted is not None and modulation is not None:
        correct = str(predicted).strip().upper() == str(modulation).strip().upper()
    pred_1d = _pick(c, "pred_1d", "pred_resnet1d", "prediction_1d")
    pred_2d = _pick(c, "pred_2d", "pred_spectrogram_cnn", "prediction_2d")
    top3 = _pick(c, "top3_fusion", "top_3_fusion", "top3")
    top3_correct = _to_bool(_pick(c, "mod_top3_correct", "top3_correct"))
    fusion_confidence = _to_float(_pick(c, "fusion_confidence", "confidence"))

    # CRC / payload fields (top-1 vs top-k)
    crc_top1 = _capture_lookup(c, "top1_crc_pass", "top1_crc_passed", "crc_pass_top1", "crc_pass_top_1", "crc_pass", "crc_passed", "crc_ok", "crc_valid")
    crc_topk = _capture_lookup(c, "topk_crc_pass", "top_k_crc_pass", "topk_crc_passed", "crc_pass_topk", "crc_pass_top_k", "beam_crc_pass", "mode_b_crc_pass", "topk_crc", "crc_pass_top_k_beam")
    payload_top1 = _capture_lookup(c, "top1_payload_exact", "payload_exact_top1", "payload_exact", "payload_match", "payload_ok", "payload_exact_top_1")
    payload_topk = _capture_lookup(c, "topk_payload_exact", "top_k_payload_exact", "payload_exact_topk", "payload_exact_top_k", "beam_payload_exact", "mode_b_payload_exact")
    fnf = _capture_lookup(c, "frame_not_found", "frame_missing", "no_frame", "not_found")
    if fnf is None:
        fnf = _to_bool(_pick(blind, "frame_not_found", "frame_missing", "no_frame"))
    crc_top1_b = _to_bool(crc_top1)
    crc_topk_b = _to_bool(crc_topk)
    if crc_topk_b is None:
        crc_topk_b = crc_top1_b
    payload_top1_b = _to_bool(payload_top1)
    payload_topk_b = _to_bool(payload_topk)
    if payload_topk_b is None:
        payload_topk_b = payload_top1_b

    # Candidate evidence list (artifact rows store a JSON string in topk_candidate_trace)
    candidates_raw = _pick(c, "candidates", "candidate_evidence", "evaluated_candidates", "candidate_results", "top_k_candidates", "beam", "topk_candidate_trace")
    if candidates_raw is None:
        candidates_raw = _pick(blind, "candidates", "candidate_evidence", "evaluated_candidates", "candidate_results")
    if isinstance(candidates_raw, str):
        try:
            parsed = json.loads(candidates_raw)
            candidates_raw = parsed if isinstance(parsed, list) else None
        except Exception:
            candidates_raw = None
    candidates = _normalize_candidate_list(candidates_raw)
    # Parse string-encoded fusion top-3 / baud candidates from compact CSV-like rows
    if isinstance(top3, str):
        s = top3.strip()
        if s.startswith("["):
            try:
                top3 = json.loads(s)
            except Exception:
                top3 = [x.strip() for x in s.strip("[]").split(",") if x.strip()]
        else:
            top3 = [x.strip() for x in s.replace(",", "|").split("|") if x.strip()]
    baud_raw_val = c.get("baud_candidates_top")
    if isinstance(baud_raw_val, str):
        try:
            parsed = json.loads(baud_raw_val)
            baud_candidates_top = parsed if isinstance(parsed, list) else None
        except Exception:
            baud_candidates_top = None
    else:
        baud_candidates_top = baud_raw_val

    # Frame / sync / demod evidence containers
    frame = _as_dict(_pick(c, "frame", "frames", "frame_result"))
    crc_info = _as_dict(_pick(c, "crc", "crc_result", "crc_validation"))
    sync = _as_dict(_pick(c, "sync", "synchronization", "sync_result"))
    demod = _as_dict(_pick(c, "demod", "demodulation", "demod_result"))
    pipeline = _as_dict(_pick(c, "pipeline", "recovery_detail", "details", "pipeline_result"))
    if not frame and isinstance(pipeline.get("frame"), dict):
        frame = pipeline["frame"]
    if not crc_info and isinstance(pipeline.get("crc"), dict):
        crc_info = pipeline["crc"]
    if not sync and isinstance(pipeline.get("sync"), dict):
        sync = pipeline["sync"]

    payload_hex = _capture_lookup(c, "payload_hex", "recovered_payload_hex", "payload", "payload_bytes", "decoded_payload")
    payload_ascii = _capture_lookup(c, "payload_ascii", "payload_text", "payload_preview", "decoded_text")
    reference_payload = _pick(ref, "payload_hex", "payload", "payload_ascii", "payload_text")
    if reference_payload is None:
        reference_payload = _pick(c, "payload_hex_gt", "reference_payload_hex", "reference_payload", "ground_truth_payload_hex", "gt_payload_hex", "gt_payload", "true_payload")
    target_latency = _to_float(_pick(c, "topk_latency_ms", "top1_latency_ms", "latency_ms", "recovery_latency_ms", "total_latency_ms", "avg_latency_ms", "elapsed_ms"))
    winner = _pick(c, "topk_winner", "topk_winner_mod", "top1_winner", "winner")
    top1_candidate = _pick(c, "top1_candidate", "top1_winner_mod", "top1_candidates_top", "top1_winner")
    failed_reason = _pick(c, "topk_failed_reason", "topk_failure_reason", "failed_reason", "processing_error")
    if failed_reason is None:
        if _to_bool(c.get("topk_frame_not_found")):
            failed_reason = "frame not found (no sync/CRC-valid frame in beam)"
        elif crc_topk_b is False:
            failed_reason = "CRC failed / no valid frame"
    # Recovered payload: prefer topk payload, else the selected candidate's payload
    selected_cand = next((x for x in candidates if x.get("selected") or x.get("winner")), None)
    if not payload_hex and selected_cand is not None:
        payload_hex = selected_cand.get("payload_hex")
    if not payload_hex and isinstance(blind, dict) and blind.get("payload_hex"):
        payload_hex = blind.get("payload_hex")
    if not payload_hex and isinstance(c.get("topk"), dict):
        payload_hex = c["topk"].get("payload_hex")

    return {
        "raw": c,
        "index": idx,
        "capture_id": capture_id,
        "anonymous_id": anonymous_id,
        "modulation": str(modulation) if modulation is not None else None,
        "snr_db": snr_db,
        "predicted_modulation": str(predicted) if predicted is not None else None,
        "pred_1d": str(pred_1d) if pred_1d is not None else None,
        "pred_2d": str(pred_2d) if pred_2d is not None else None,
        "top3_fusion": top3,
        "top3_correct": top3_correct,
        "fusion_confidence": fusion_confidence,
        "correct": correct,
        "crc_pass": crc_topk_b if crc_topk_b is not None else crc_top1_b,
        "crc_top1": crc_top1_b,
        "crc_topk": crc_topk_b,
        "payload_exact": payload_topk_b if payload_topk_b is not None else payload_top1_b,
        "payload_top1": payload_top1_b,
        "payload_topk": payload_topk_b,
        "frame_not_found": _to_bool(fnf),
        "latency_ms": target_latency,
        "top1_latency_ms": _to_float(_pick(c, "top1_latency_ms")),
        "topk_latency_ms": _to_float(_pick(c, "topk_latency_ms")),
        "top1_candidate": str(top1_candidate) if top1_candidate is not None else None,
        "topk_winner": str(winner) if winner is not None else None,
        "topk_failed_reason": str(failed_reason) if failed_reason is not None else None,
        "false_positive": _to_bool(_pick(c, "topk_false_positive", "top1_false_positive", "false_positive")),
        "baud_est_hz": _to_float(_pick(c, "baud_est_hz", "baud_estimate_hz", "symbol_rate_hz_est")),
        "baud_candidates_top": baud_candidates_top,
        "candidates_evaluated": _to_int(_pick(c, "topk_candidates_evaluated", "top1_candidates_evaluated")),
        "top1_candidates_evaluated": _to_int(_pick(c, "top1_candidates_evaluated")),
        "topk_candidates_evaluated": _to_int(_pick(c, "topk_candidates_evaluated")),
        "candidates": candidates,
        "candidate_raw": candidates_raw,
        "frame": frame,
        "crc_info": crc_info,
        "sync": sync,
        "demod": demod,
        "pipeline": pipeline,
        "payload_hex": str(payload_hex) if payload_hex is not None else None,
        "payload_ascii": str(payload_ascii) if payload_ascii is not None else None,
        "reference_payload": str(reference_payload) if reference_payload is not None else None,
        "reference": ref,
        "blind": blind,
    }


def _normalize_candidate_list(raw: Any) -> List[Dict[str, Any]]:
    items: List[Any] = []
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, dict):
        inner = _pick(raw, "candidates", "evaluated_candidates", "rows", "items", "beam")
        if isinstance(inner, list):
            items = inner
    out: List[Dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        mod = _pick(item, "modulation", "candidate", "mod", "hypothesis", "predicted_modulation", "label", "pipeline_id", "name")
        rank = _to_int(_pick(item, "rank", "final_rank", "beam_rank", "order", "position"))
        status = _pick(item, "status", "state", "result", "outcome", "disposition")
        sync_val = _pick(item, "sync_ok", "synchronized", "sync_success", "sync_found", "sync", "timing_locked")
        sync_ok = _to_bool(sync_val)
        if sync_ok is None and isinstance(sync_val, str):
            sync_ok = True if any(t in sync_val.upper() for t in ("OK", "SUCCESS", "LOCK", "FOUND", "PASS", "TRUE")) else False
        demod_val = _pick(item, "demod_ok", "demodulated", "demod_success", "demod_status", "demod")
        demod_ok = _to_bool(demod_val)
        if demod_ok is None and isinstance(demod_val, str):
            demod_ok = True if any(t in demod_val.upper() for t in ("OK", "SUCCESS", "COMPLETE", "PASS", "TRUE", "DECODED")) else False
        crc_ok = _to_bool(_pick(item, "crc_pass", "crc_passed", "crc_ok", "crc_valid", "crc"))
        payload_ok = _to_bool(_pick(item, "payload_exact", "payload_ok", "payload_match"))
        reason = _pick(item, "rejection_reason", "reject_reason", "reason", "rejected_reason", "failure_reason", "note", "notes")
        selected = _to_bool(_pick(item, "selected", "winner", "chosen", "is_winner", "final"))
        if selected is None:
            selected = bool(_pick(item, "final_rank") == 1 or rank == 1)
        if not reason:
            if crc_ok is False:
                reason = "CRC failed" if fnf_text(item) is None else "frame not found / CRC failed"
            elif sync_ok is False:
                reason = "synchronization failed"
            elif demod_ok is False:
                reason = "demodulation failed"
            elif status:
                reason = str(status)
            elif selected:
                reason = "selected as final candidate"
            else:
                reason = "not selected (higher-ranked candidate accepted)"
        out.append({
            "index": idx,
            "rank": rank if rank is not None else idx + 1,
            "modulation": str(mod) if mod is not None else "—",
            "source": str(_pick(item, "source", "mode", "beam", "origin", "pipeline", "candidate_policy", default="candidate beam")),
            "symbol_rate_hz": _to_float(_pick(item, "symbol_rate_hz", "baud_hz", "rate_hz", "symbol_rate")),
            "priority": _pick(item, "priority", "priority_score", "score"),
            "sync_ok": sync_ok,
            "sync_score": _to_float(_pick(item, "sync_score", "sync_metric")),
            "symbol_count": _to_int(_pick(item, "symbol_count", "n_symbols")),
            "sync_found": _to_bool(_pick(item, "sync_found")),
            "demod_ok": demod_ok,
            "demod_status": _pick(item, "demod_status", "demod_state"),
            "crc_ok": crc_ok,
            "payload_ok": payload_ok,
            "payload_hex": _pick(item, "payload_hex", "payload"),
            "status": str(status) if status is not None else None,
            "rejection_reason": str(reason) if reason is not None else None,
            "selected": selected,
            "winner": _to_bool(_pick(item, "winner")),
            "latency_ms": _to_float(_pick(item, "latency_ms", "eval_latency_ms")),
            "raw": item,
        })
    out.sort(key=lambda c: c["rank"])
    return out


def normalize_candidate_evidence(raw: Any) -> List[Dict[str, Any]]:
    """Public wrapper: normalizes R2 candidate evidence lists (artifact or live runner)."""
    return _normalize_candidate_list(raw)


def to_bool_loose(value: Any) -> Optional[bool]:
    """Public wrapper for tolerant boolean parsing of artifact/runner fields."""
    return _to_bool(value)


def fnf_text(item: Dict[str, Any]) -> Optional[str]:
    v = _pick(item, "frame_not_found", "frame_missing", "no_frame")
    return str(v) if v is not None else None


def _extract_topk(topk: Dict[str, Any], raw: Dict[str, Any], captures: List[Dict[str, Any]],
                  recovery: Dict[str, Any]) -> Dict[str, Any]:
    """Normalizes the Top-1 vs Top-K comparison from artifact or capture rows."""
    out: Dict[str, Any] = {
        "present": False,
        "K": None,
        "top1": {"crc_rate": None, "payload_rate": None, "successes": None, "evaluated": None, "latency_ms": None, "false_positive_rate": None},
        "topk": {"crc_rate": None, "payload_rate": None, "successes": None, "evaluated": None, "latency_ms": None, "false_positive_rate": None},
        "improvement_pp": None,
        "relative_pct": None,
        "per_modulation": [],
        "raw": topk,
        "derived_from_captures": False,
    }
    t = _as_dict(topk)
    # Alternate containers
    if not t:
        for src in (raw, recovery):
            for key in ("topk_comparison", "top_k_comparison", "topk", "top_k", "candidate_recovery", "top1_vs_topk", "top_1_vs_top_k"):
                if isinstance(src.get(key), dict) and src[key]:
                    t = src[key]
                    break
            if t:
                break
        if not t:
            for src in (raw,):
                for key in ("topk_comparison", "top_k_comparison", "topk", "top_k"):
                    if isinstance(src.get(key), list):
                        t = {"per_modulation": src[key]}
                        break

    def rate(obj: Dict[str, Any], *keys: str) -> Optional[float]:
        for k in keys:
            if k in obj and obj[k] is not None and not isinstance(obj[k], (dict, list)):
                r = _to_percent(obj[k])
                if r is not None:
                    return r
        return None

    def count(obj: Dict[str, Any], *keys: str) -> Optional[int]:
        for k in keys:
            if k in obj and obj[k] is not None and not isinstance(obj[k], (dict, list)):
                c = _to_int(obj[k])
                if c is not None:
                    return c
        return None

    if t:
        # Identify blocks
        top1_block = _first_dict(
            t.get("top1"), t.get("top_1"), t.get("top1_only"), t.get("baseline"),
            t.get("mode_a"), t.get("single"), t.get("top_1_only"), t.get("top1_mode"),
        )
        topk_block = _first_dict(
            t.get("topk"), t.get("top_k"), t.get("beam"), t.get("mode_b"),
            t.get("top_k_beam"), t.get("topk_beam"), t.get("top_k_mode"), t.get("topk_mode"),
        )
        # Some schemas: {"mode_a": {...}, "mode_b": {...}}
        if not top1_block and isinstance(t.get("mode_a"), dict):
            top1_block = t["mode_a"]
        if not topk_block and isinstance(t.get("mode_b"), dict):
            topk_block = t["mode_b"]
        comp = _as_dict(t.get("comparison"))
        comp_at = _first_dict(
            comp.get("snr_ge_12"), comp.get("snr_ge_12_db"), comp.get("at_12_db"),
            t.get("snr_ge_12"), t.get("snr_ge_12_db"),
        )
        comp_overall = _first_dict(comp.get("overall"))
        out["candidate_policy"] = t.get("candidate_policy") or comp.get("candidate_policy")
        out["status_raw"] = t.get("status") or comp.get("status")
        out["K"] = _to_int(_pick(t, "K", "k", "top_k_value", "beam_size", "beam_width", "candidates_per_capture"))
        if out["K"] is None:
            out["K"] = _to_int(_pick(topk_block, "K", "k", "beam_size", "candidates"))
        if out["K"] is None:
            out["K"] = _to_int(_pick(t, "evaluated_candidates", "candidates_evaluated", "num_candidates"))

        def prep_block(block: Dict[str, Any]) -> Dict[str, Any]:
            """Merges a mode block with its nested snr_ge_12/overall result block."""
            if not block:
                return {}
            nested = _first_dict(
                block.get("snr_ge_12"), block.get("snr_ge_12_db"), block.get("at_12_db"),
                block.get("overall"), block.get("overall_result"),
            )
            merged = dict(block)
            if nested:
                for k, v in nested.items():
                    if k not in ("name",):
                        merged[k] = v
            return merged

        def fill(block: Dict[str, Any], target: Dict[str, Any], flat_prefixes: Sequence[str]) -> None:
            if not block:
                return
            for keys, name in [
                (("crc_rate", "crc_rate_pct", "crc_pass_rate", "crc_pass_rate_pct", "crc", "pass_rate"), "crc_rate"),
                (("payload_rate", "payload_exact_rate", "payload_rate_pct", "payload_exact_rate_pct", "payload"), "payload_rate"),
                (("successes", "success", "crc_successes", "crc_passes", "crc_passed", "passed"), "successes"),
                (("evaluated", "evaluated_captures", "total", "total_evaluated", "captures", "n", "evaluated_candidates"), "evaluated"),
                (("avg_latency_ms", "mean_latency_ms", "latency_ms", "average_latency_ms"), "latency_ms"),
                (("false_positive_rate", "false_positive_rate_pct", "fp_rate", "accidental_validation_rate"), "false_positive_rate"),
            ]:
                if name == "crc_rate":
                    v = rate(block, *keys)
                elif name == "payload_rate":
                    v = rate(block, *keys)
                elif name == "false_positive_rate":
                    v = rate(block, *keys)
                elif name == "latency_ms":
                    v = _to_float(_pick(block, *keys))
                else:
                    v = count(block, *keys)
                if v is None:
                    # Try flat keys like top1_crc_rate / topk_crc_rate
                    for pref in flat_prefixes:
                        for key in keys:
                            fk = f"{pref}_{key}"
                            if fk in t and not isinstance(t[fk], (dict, list)):
                                if name in ("crc_rate", "payload_rate", "false_positive_rate"):
                                    v = _to_percent(t[fk])
                                elif name == "latency_ms":
                                    v = _to_float(t[fk])
                                else:
                                    v = _to_int(t[fk])
                                if v is not None:
                                    break
                        if v is not None:
                            break
                if v is not None and target.get(name) is None:
                    target[name] = v

        fill(prep_block(top1_block), out["top1"], ("top1", "top_1", "mode_a", "baseline"))
        fill(prep_block(topk_block), out["topk"], ("topk", "top_k", "mode_b", "beam"))
        # Comparison block is the authoritative Top-1 vs Top-K summary in the official artifact.
        if comp_at:
            if out["top1"]["crc_rate"] is None:
                out["top1"]["crc_rate"] = _to_percent(_pick(comp_at, "top1_crc_rate_pct", "top1_crc_rate", "top1_crc_pass_rate_pct"))
            if out["topk"]["crc_rate"] is None:
                out["topk"]["crc_rate"] = _to_percent(_pick(comp_at, "topk_crc_rate_pct", "topk_crc_rate", "top_k_crc_rate_pct", "topk_crc_pass_rate_pct"))
            if out["top1"]["payload_rate"] is None:
                out["top1"]["payload_rate"] = _to_percent(_pick(comp_at, "top1_payload_exact_pct", "top1_payload_rate", "top1_payload_rate_pct"))
            if out["topk"]["payload_rate"] is None:
                out["topk"]["payload_rate"] = _to_percent(_pick(comp_at, "topk_payload_exact_pct", "topk_payload_rate", "topk_payload_rate_pct"))
            if out["top1"]["successes"] is None:
                out["top1"]["successes"] = _to_int(_pick(comp_at, "top1_successes", "top1_passed"))
            if out["topk"]["successes"] is None:
                out["topk"]["successes"] = _to_int(_pick(comp_at, "topk_successes", "topk_passed"))
            if out["top1"]["evaluated"] is None:
                out["top1"]["evaluated"] = _to_int(_pick(comp_at, "evaluated", "total_evaluated", "top1_evaluated", "n"))
            if out["topk"]["evaluated"] is None:
                out["topk"]["evaluated"] = _to_int(_pick(comp_at, "evaluated", "total_evaluated", "topk_evaluated", "n"))
        # Flat top-level fields
        for key, name in [
            (("top1_crc_rate", "top1_crc_pass_rate", "top_1_crc_rate", "baseline_crc_rate", "mode_a_crc_rate", "crc_rate_top1", "top1_crc_rate_pct"), "top1_crc"),
            (("topk_crc_rate", "top_k_crc_rate", "topk_crc_pass_rate", "beam_crc_rate", "mode_b_crc_rate", "crc_rate_topk", "topk_crc_rate_pct"), "topk_crc"),
            (("top1_payload_rate", "top_1_payload_rate", "baseline_payload_rate", "payload_rate_top1"), "top1_payload"),
            (("topk_payload_rate", "top_k_payload_rate", "beam_payload_rate", "payload_rate_topk"), "topk_payload"),
        ]:
            for k in key:
                if k in t and t[k] is not None and not isinstance(t[k], (dict, list)):
                    v = _to_percent(t[k])
                    if name == "top1_crc" and out["top1"]["crc_rate"] is None:
                        out["top1"]["crc_rate"] = v
                    elif name == "topk_crc" and out["topk"]["crc_rate"] is None:
                        out["topk"]["crc_rate"] = v
                    elif name == "top1_payload" and out["top1"]["payload_rate"] is None:
                        out["top1"]["payload_rate"] = v
                    elif name == "topk_payload" and out["topk"]["payload_rate"] is None:
                        out["topk"]["payload_rate"] = v
                    break

        # Improvement fields
        imp_block = _first_dict(comp_at, comp_overall, t.get("improvement"), t.get("improvements"), t.get("delta"))
        abs_pp = None
        rel_pct = None
        if imp_block:
            abs_pp = _to_float(_pick(
                imp_block, "absolute_improvement_pp", "absolute_pp", "absolute", "pp",
                "crc_rate_improvement_pp", "crc_pp", "absolute_improvement", "delta_pp",
            ))
            rel_pct = _to_float(_pick(
                imp_block, "relative_improvement_pct", "relative_pct", "relative",
                "relative_improvement", "relative_percent", "improvement_pct",
            ))
        for key in ("absolute_pp", "absolute_improvement_pp", "crc_rate_improvement_pp", "improvement_pp", "crc_improvement_pp", "delta_pp"):
            if abs_pp is None and t.get(key) is not None:
                abs_pp = _to_float(t.get(key))
        for key in ("relative_pct", "relative_improvement_pct", "relative_improvement", "improvement_pct", "relative_percent"):
            if rel_pct is None and t.get(key) is not None:
                rel_pct = _to_float(t.get(key))
        if abs_pp is None and comp_overall:
            abs_pp = _to_float(_pick(comp_overall, "absolute_improvement_pp", "absolute_pp", "delta_pp", "improvement_pp"))
            if rel_pct is None:
                rel_pct = _to_float(_pick(comp_overall, "relative_improvement_pct", "relative_pct"))
        out["improvement_pp"] = abs_pp
        out["relative_pct"] = rel_pct

        # False-positive rates (top1 vs topk) and latency comparison
        fpr = _as_dict(t.get("false_positive_rate_pct") or t.get("false_positive_rate"))
        if fpr:
            if out["top1"]["false_positive_rate"] is None:
                out["top1"]["false_positive_rate"] = _to_percent(_pick(fpr, "top1", "mode_a", "top_1"))
            if out["topk"]["false_positive_rate"] is None:
                out["topk"]["false_positive_rate"] = _to_percent(_pick(fpr, "topk", "top_k", "mode_b", "beam"))
        lat_comp = _as_dict(comp.get("avg_latency_ms") or t.get("avg_latency_ms"))
        if lat_comp:
            if out["top1"]["latency_ms"] is None:
                out["top1"]["latency_ms"] = _to_float(_pick(lat_comp, "top1", "mode_a", "top_1"))
            if out["topk"]["latency_ms"] is None:
                out["topk"]["latency_ms"] = _to_float(_pick(lat_comp, "topk", "top_k", "mode_b", "beam"))

        # Per-modulation rows
        pm = _pick(
            comp, "by_modulation_snr_ge_12", "by_modulation", "per_modulation",
        ) or _pick(t, "per_modulation", "per_mod", "per_modulation_comparison", "by_modulation", "modulation_breakdown", "rows")
        pm_rows: List[Dict[str, Any]] = []
        items: List[Tuple[Optional[str], Any]] = []
        if isinstance(pm, list):
            items = [(None, x) for x in pm]
        elif isinstance(pm, dict):
            if any(k in pm for k in ("rows", "items", "data")):
                inner = _pick(pm, "rows", "items", "data")
                if isinstance(inner, list):
                    items = [(None, x) for x in inner]
                elif isinstance(inner, dict):
                    items = [(str(k), v) for k, v in inner.items()]
            else:
                items = [(str(k), v) for k, v in pm.items()]
        for mod_key, val in items:
            if not isinstance(val, dict):
                continue
            mod = _pick(val, "modulation", "mod", "name", "class", default=mod_key)
            t1 = _first_dict(val.get("top1"), val.get("top_1"), val.get("baseline"), val.get("mode_a"), val.get("top1_only"))
            t2 = _first_dict(val.get("topk"), val.get("top_k"), val.get("beam"), val.get("mode_b"), val.get("top_k_beam"))
            t1_crc = rate(t1, "crc_rate", "crc_pass_rate", "crc_rate_pct") if t1 else None
            t2_crc = rate(t2, "crc_rate", "crc_pass_rate", "crc_rate_pct") if t2 else None
            if t1_crc is None:
                t1_crc = _to_percent(_pick(val, "top1_crc_rate_pct", "top1_crc_rate", "crc_rate_top1", "top1_rate", "mode_a_crc_rate", "baseline_crc_rate"))
            if t2_crc is None:
                t2_crc = _to_percent(_pick(val, "topk_crc_rate_pct", "topk_crc_rate", "top_k_crc_rate_pct", "top_k_crc_rate", "crc_rate_topk", "topk_rate", "mode_b_crc_rate", "beam_crc_rate"))
            if t1_crc is None:
                t1_crc = rate(val, "top1_crc_rate", "crc_rate_top1")
            if t2_crc is None:
                t2_crc = rate(val, "topk_crc_rate", "top_k_crc_rate", "crc_rate_topk")
            imp = _to_float(_pick(val, "delta_pp", "improvement_pp", "absolute_pp", "crc_improvement_pp", "improvement"))
            if imp is None and t1_crc is not None and t2_crc is not None:
                imp = t2_crc - t1_crc
            pm_rows.append({
                "modulation": str(mod or "—"),
                "top1_crc_rate": t1_crc,
                "topk_crc_rate": t2_crc,
                "top1_payload_rate": _to_percent(_pick(val, "top1_payload_exact_pct", "top1_payload_rate", "payload_rate_top1")) or (rate(t1, "payload_rate", "payload_exact_rate", "payload_exact_pct") if t1 else None),
                "topk_payload_rate": _to_percent(_pick(val, "topk_payload_exact_pct", "topk_payload_rate", "top_k_payload_rate", "payload_rate_topk")) or (rate(t2, "payload_rate", "payload_exact_rate", "payload_exact_pct") if t2 else None),
                "improvement_pp": imp,
                "evaluated": count(val, "evaluated", "total", "n") or count(t1, "evaluated", "total") or count(t2, "evaluated", "total"),
                "top1_successes": count(val, "top1_successes", "top1_passed") or count(t1, "successes", "passed"),
                "topk_successes": count(val, "topk_successes", "top_k_successes", "topk_passed") or count(t2, "successes", "passed"),
                "raw": val,
            })
        out["per_modulation"] = pm_rows

        # Derive overall from per-mod when overall rates missing
        if out["top1"]["crc_rate"] is None and pm_rows:
            tot = sum(r["evaluated"] or 0 for r in pm_rows)
            if tot:
                s1 = sum(r["top1_successes"] or 0 for r in pm_rows)
                s2 = sum(r["topk_successes"] or 0 for r in pm_rows)
                out["top1"]["evaluated"] = tot
                out["topk"]["evaluated"] = tot
                out["top1"]["successes"] = s1
                out["topk"]["successes"] = s2
                out["top1"]["crc_rate"] = s1 / tot * 100.0
                out["topk"]["crc_rate"] = s2 / tot * 100.0

        if out["top1"]["crc_rate"] is not None or out["topk"]["crc_rate"] is not None:
            out["present"] = True

    # Derive from captures when the artifact does not carry a topk block
    if not out["present"] and captures:
        rows = [c for c in captures if c.get("crc_top1") is not None or c.get("crc_topk") is not None]
        if rows:
            top1_vals = [c for c in rows if c.get("crc_top1") is not None]
            topk_vals = [c for c in rows if c.get("crc_topk") is not None]
            t1_rate = (sum(1 for c in top1_vals if c["crc_top1"]) / len(top1_vals) * 100.0) if top1_vals else None
            tk_rate = (sum(1 for c in topk_vals if c["crc_topk"]) / len(topk_vals) * 100.0) if topk_vals else None
            t1_pay = [c for c in rows if c.get("payload_top1") is not None]
            tk_pay = [c for c in rows if c.get("payload_topk") is not None]
            out["top1"].update({
                "crc_rate": t1_rate,
                "evaluated": len(top1_vals),
                "successes": sum(1 for c in top1_vals if c["crc_top1"]),
                "payload_rate": (sum(1 for c in t1_pay if c["payload_top1"]) / len(t1_pay) * 100.0) if t1_pay else None,
            })
            out["topk"].update({
                "crc_rate": tk_rate,
                "evaluated": len(topk_vals),
                "successes": sum(1 for c in topk_vals if c["crc_topk"]),
                "payload_rate": (sum(1 for c in tk_pay if c["payload_topk"]) / len(tk_pay) * 100.0) if tk_pay else None,
            })
            if t1_rate is not None and tk_rate is not None:
                out["improvement_pp"] = tk_rate - t1_rate
                out["relative_pct"] = ((tk_rate - t1_rate) / t1_rate * 100.0) if t1_rate > 0 else None
                out["present"] = True
                out["derived_from_captures"] = True
                # per-mod
                grouped: Dict[str, List[Dict[str, Any]]] = {}
                for c in rows:
                    if c.get("modulation") and c.get("crc_top1") is not None and c.get("crc_topk") is not None:
                        grouped.setdefault(str(c["modulation"]), []).append(c)
                for mod in sorted(grouped):
                    grp = grouped[mod]
                    r1 = sum(1 for c in grp if c["crc_top1"]) / len(grp) * 100.0
                    r2 = sum(1 for c in grp if c["crc_topk"]) / len(grp) * 100.0
                    out["per_modulation"].append({
                        "modulation": mod,
                        "top1_crc_rate": r1,
                        "topk_crc_rate": r2,
                        "improvement_pp": r2 - r1,
                        "evaluated": len(grp),
                        "top1_successes": sum(1 for c in grp if c["crc_top1"]),
                        "topk_successes": sum(1 for c in grp if c["crc_topk"]),
                    })
    # Fallback: compute improvement if missing but rates exist
    if out["improvement_pp"] is None and out["top1"].get("crc_rate") is not None and out["topk"].get("crc_rate") is not None:
        out["improvement_pp"] = out["topk"]["crc_rate"] - out["top1"]["crc_rate"]
    if out["relative_pct"] is None and out["improvement_pp"] is not None and out["top1"].get("crc_rate"):
        out["relative_pct"] = out["improvement_pp"] / out["top1"]["crc_rate"] * 100.0
    return out


def _normalize_top3(raw: Any) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    if isinstance(raw, dict):
        raw = [{"modulation": k, "probability": v} for k, v in raw.items()]
    if isinstance(raw, list):
        for idx, item in enumerate(raw):
            if isinstance(item, dict):
                m = _pick(item, "modulation", "class", "label", "name", "pred", "prediction")
                p = _to_float(_pick(item, "probability", "prob", "confidence", "score", "p"))
                if m is not None:
                    out.append({"rank": idx + 1, "modulation": str(m), "probability": p})
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                out.append({"rank": idx + 1, "modulation": str(item[0]), "probability": _to_float(item[1])})
            elif isinstance(item, str):
                out.append({"rank": idx + 1, "modulation": item, "probability": None})
    return out


def _normalize_demo_capture(demo: Any, role: str) -> Optional[Dict[str, Any]]:
    """Normalizes captures.demo.{success,difficult} from the verified R2 artifact."""
    if not isinstance(demo, dict):
        return None
    preds = _as_dict(demo.get("predictions"))
    m1_raw = _pick(preds, "resnet1d", "resnet_1d", "1d")
    m2_raw = _pick(preds, "spectrogram_cnn", "spectrogram_2d", "cnn_2d", "2d")
    mf_raw = _pick(preds, "fusion")
    m1 = _normalize_model_entry(m1_raw)
    m2 = _normalize_model_entry(m2_raw)
    mf = _normalize_model_entry(mf_raw)
    # Predictions may be plain strings or {predicted_class, confidence}
    if mf["label"] is None and isinstance(mf_raw, str):
        mf["label"] = mf_raw
    top3 = _normalize_top3(_pick(preds, "top3", "top_k", "top3_fusion"))
    if not top3 and mf.get("top_k"):
        top3 = [{"rank": i + 1, "modulation": x["modulation"], "probability": x.get("probability")} for i, x in enumerate(mf["top_k"])]
    if mf["label"] is None and top3:
        mf["label"] = top3[0]["modulation"]
    if mf["confidence"] is None and top3 and top3[0].get("probability") is not None:
        mf["confidence"] = top3[0]["probability"]

    baud_raw = _as_dict(demo.get("baud_estimation") or demo.get("baud"))
    baud_top = _normalize_top3(_pick(baud_raw, "top_candidates", "candidates", "top_k", "topk"))
    baud_candidates: List[Dict[str, Any]] = []
    for idx, item in enumerate(_as_list(_pick(baud_raw, "top_candidates", "candidates", "top_k", "topk"))):
        if isinstance(item, dict):
            rate = _pick(item, "rate_hz", "symbol_rate_hz", "baud", "baud_hz", "candidate_hz", "hz", "rate")
            score = _pick(item, "score", "probability", "xgb_score", "confidence", "support")
            baud_candidates.append({
                "rank": _to_int(_pick(item, "rank")) or idx + 1,
                "rate_hz": _to_float(rate),
                "score": _to_float(score),
                "supported_by": item.get("supported_by") or item.get("sources"),
                "raw": item,
            })
        else:
            baud_candidates.append({"rank": idx + 1, "rate_hz": _to_float(item), "score": None, "raw": item})
    baud = {
        "best_hz": _to_float(_pick(baud_raw, "best_hz", "best", "estimated_hz", "best_symbol_rate_hz")),
        "top_candidates": baud_candidates,
        "raw": baud_raw,
    }
    if baud["best_hz"] is None and baud_candidates:
        baud["best_hz"] = baud_candidates[0]["rate_hz"]

    candidates = _normalize_candidate_list(_pick(demo, "candidate_evidence", "candidates", "evaluated_candidates"))
    winner = next((c for c in candidates if c.get("selected")), None)
    if winner is None and candidates:
        winner = candidates[0]
    ref = _as_dict(demo.get("reference") or demo.get("ground_truth"))
    comp = _as_dict(demo.get("comparison"))
    reference = {
        "modulation": _pick(ref, "modulation", "mod", "label"),
        "snr_db": _to_float(_pick(ref, "snr_db", "snr")),
        "sps": _to_float(ref.get("sps")),
        "symbol_rate_hz": _to_float(_pick(ref, "symbol_rate_hz", "baud_hz", "symbol_rate")),
        "cfo_hz": _to_float(_pick(ref, "cfo_hz", "cfo")),
        "payload_hex": _pick(ref, "payload_hex", "payload", "payload_ascii"),
        "crc16": _pick(ref, "crc16", "crc"),
        "raw": ref,
    }
    comparison = {
        "mod_top1_correct": _to_bool(_pick(comp, "mod_top1_correct", "correct", "top1_correct")),
        "mod_top3_correct": _to_bool(_pick(comp, "mod_top3_correct", "top3_correct")),
        "crc_pass": _to_bool(_pick(comp, "topk_crc_pass", "crc_pass", "crc_passed", "crc_ok")),
        "payload_exact": _to_bool(_pick(comp, "topk_payload_exact", "payload_exact", "payload_match", "payload_ok")),
        "top1_crc_pass": _to_bool(_pick(comp, "top1_crc_pass")),
        "top1_payload_exact": _to_bool(_pick(comp, "top1_payload_exact")),
        "topk_winner_mod": _pick(comp, "topk_winner_mod"),
        "topk_winner_baud_hz": _to_float(_pick(comp, "topk_winner_baud_hz")),
        "topk_winner_rank": _to_int(_pick(comp, "topk_winner_rank")),
        "topk_candidates_evaluated": _to_int(_pick(comp, "topk_candidates_evaluated")),
        "rescued_by_beam": _to_bool(_pick(comp, "rescued_by_beam")),
        "raw": comp,
    }
    # Derive missing comparison booleans from winner / reference
    topk_info = _as_dict(demo.get("topk"))
    payload_hex = topk_info.get("payload_hex") or (winner.get("payload_hex") if winner else None)
    if comparison["crc_pass"] is None and winner is not None:
        comparison["crc_pass"] = winner.get("crc_ok")
    if comparison["crc_pass"] is None and topk_info.get("crc_pass") is not None:
        comparison["crc_pass"] = _to_bool(topk_info.get("crc_pass"))
    # Compare recovered payload against reference (post-hoc, for the comparison panel)
    ref_payload_hex = reference.get("payload_hex")
    if comparison["payload_exact"] is None and payload_hex and ref_payload_hex:
        comparison["payload_exact"] = str(payload_hex).lower() == str(ref_payload_hex).lower()
    if winner is not None and winner.get("payload_ok") is None and payload_hex and ref_payload_hex:
        winner["payload_ok"] = str(payload_hex).lower() == str(ref_payload_hex).lower()
    for c in candidates:
        if c.get("payload_ok") is None and c.get("payload_hex") and ref_payload_hex:
            c["payload_ok"] = str(c.get("payload_hex")).lower() == str(ref_payload_hex).lower()
    if comparison["mod_top1_correct"] is None and mf.get("label") and reference.get("modulation"):
        comparison["mod_top1_correct"] = str(mf["label"]).strip().upper() == str(reference["modulation"]).strip().upper()
    n_eval = comparison.get("topk_candidates_evaluated")
    if n_eval is None:
        n_eval = _to_int(topk_info.get("candidates_evaluated")) or len(candidates)
    return {
        "role": role,
        "capture_id": str(_pick(demo, "capture_id", "id", "anonymous_id", default=f"demo-{role}")),
        "anonymous_id": str(_pick(demo, "anonymous_id", "capture_id", "id", default=f"demo-{role}")),
        "blind_input_npy": _pick(demo, "blind_input_npy", "blind_input", "input_npy"),
        "models": {"1d": m1, "2d": m2, "fusion": mf, "raw": preds},
        "top3": top3,
        "fusion_label": mf.get("label"),
        "fusion_confidence": mf.get("confidence"),
        "baud": baud,
        "candidates": candidates,
        "winner": winner,
        "reference": reference,
        "comparison": comparison,
        "crc_pass": comparison.get("crc_pass"),
        "payload_exact": comparison.get("payload_exact"),
        "mod_top1_correct": comparison.get("mod_top1_correct"),
        "payload_hex": payload_hex,
        "candidates_evaluated": n_eval,
        "topk_failed_reason": topk_info.get("reason") if comparison.get("crc_pass") is False else None,
        "rescue_info": {
            "rescued_by_beam": comparison.get("rescued_by_beam"),
            "topk_winner_rank": comparison.get("topk_winner_rank"),
            "topk_winner_mod": comparison.get("topk_winner_mod"),
            "top1_crc_pass": comparison.get("top1_crc_pass"),
            "top1_payload_exact": comparison.get("top1_payload_exact"),
        },
        "raw": demo,
    }


def _extract_examples(raw: Dict[str, Any], captures: List[Dict[str, Any]],
                      demo_block: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Picks a verified-success and a difficult/failed anonymous capture for the demo."""
    rows = captures

    def find_row(cid: Any) -> Optional[Dict[str, Any]]:
        if cid is None:
            return None
        s = str(cid)
        for c in rows:
            if s in {str(c.get("capture_id")), str(c.get("anonymous_id")), str(c.get("raw", {}).get("id"))}:
                return c
        return None

    # Official artifact: captures.demo.{success,difficult} with full candidate evidence.
    if isinstance(demo_block, dict) and ("success" in demo_block or "difficult" in demo_block):
        success_demo = _normalize_demo_capture(demo_block.get("success"), "success")
        difficult_demo = _normalize_demo_capture(demo_block.get("difficult"), "difficult")
        success_row = find_row(success_demo.get("capture_id")) if success_demo else None
        difficult_row = find_row(difficult_demo.get("capture_id")) if difficult_demo else None
        return {
            "success_capture_id": success_demo.get("capture_id") if success_demo else None,
            "difficult_capture_id": difficult_demo.get("capture_id") if difficult_demo else None,
            "success": success_demo,
            "difficult": difficult_demo,
            "success_row": success_row,
            "difficult_row": difficult_row,
            "curated": True,
            "selection_rule": demo_block.get("selection_rule"),
            "source": "captures.demo (verified official artifact evidence)",
            "raw": demo_block,
        }

    explicit_success_id = None
    explicit_fail_id = None
    demo = _pick(raw, "single_capture", "single_capture_demo", "capture_demo", "demo_capture", "examples", "demo_cases")
    if isinstance(demo, dict):
        explicit_success_id = _pick(demo, "success_capture_id", "success_id", "successful_capture_id", "success", "verified_success")
        explicit_fail_id = _pick(demo, "failed_capture_id", "difficult_capture_id", "fail_id", "difficult", "failed", "failure")
        if isinstance(explicit_success_id, dict):
            explicit_success_id = _pick(explicit_success_id, "capture_id", "id", "anonymous_id")
        if isinstance(explicit_fail_id, dict):
            explicit_fail_id = _pick(explicit_fail_id, "capture_id", "id", "anonymous_id")
    elif isinstance(demo, list):
        for item in demo:
            if isinstance(item, dict):
                role = str(_pick(item, "role", "label", "kind", "outcome", "type", default="")).lower()
                cid = _pick(item, "capture_id", "id", "anonymous_id")
                if cid:
                    if "success" in role or "pass" in role:
                        explicit_success_id = cid
                    elif "fail" in role or "difficult" in role or "hard" in role:
                        explicit_fail_id = cid

    rows = captures

    def find_row(cid: Any) -> Optional[Dict[str, Any]]:
        if cid is None:
            return None
        s = str(cid)
        for c in rows:
            if s in {str(c.get("capture_id")), str(c.get("anonymous_id")), str(c.get("raw", {}).get("id"))}:
                return c
        return None

    def enriched(c: Dict[str, Any]) -> bool:
        return bool(c.get("candidates")) or bool(c.get("frame")) or bool(c.get("crc_info")) or bool(c.get("sync")) or bool(c.get("pipeline"))

    success_row = find_row(explicit_success_id)
    fail_row = find_row(explicit_fail_id)
    if success_row is None:
        # Verified success: prefer a capture where the Top-K beam passed CRC with candidates evidence
        cands = [c for c in rows if c.get("crc_pass") is True and (c.get("correct") is not False)]
        cands.sort(key=lambda c: (0 if enriched(c) else 1, 0 if c.get("payload_exact") else 1, 0 if c.get("crc_topk") else 1))
        success_row = cands[0] if cands else None
    if fail_row is None:
        cands = [c for c in rows if c.get("crc_pass") is False]
        cands.sort(key=lambda c: (0 if enriched(c) else 1, 0 if (c.get("snr_db") or 0) >= 10 else 1, 0 if c.get("correct") else 1))
        fail_row = cands[0] if cands else None
    # Ensure distinct rows
    if success_row is not None and fail_row is not None and success_row is fail_row:
        for c in rows:
            if c is not success_row and c.get("crc_pass") is False:
                fail_row = c
                break
    return {
        "success_capture_id": success_row.get("capture_id") if success_row else None,
        "difficult_capture_id": fail_row.get("capture_id") if fail_row else None,
        "success": success_row,
        "difficult": fail_row,
        "success_row": success_row,
        "difficult_row": fail_row,
        "curated": explicit_success_id is not None or explicit_fail_id is not None,
        "source": "capture rows (fallback selection)",
        "raw": demo,
    }


def _extract_integrity(raw: Dict[str, Any], r2_provenance: Dict[str, Any]) -> Dict[str, Any]:
    """Normalizes the blind integrity audit (R2 technical_evidence.blind_integrity)."""
    tech = _as_dict(raw.get("technical_evidence"))
    block = None
    for key in ("blind_integrity", "integrity", "blind_integrity_audit", "integrity_audit", "audit", "integrity_checks"):
        if raw.get(key) is not None:
            block = raw[key]
            break
    if block is None:
        for key in ("blind_integrity", "integrity", "integrity_audit", "audit", "blind_integrity_audit"):
            if tech.get(key) is not None:
                block = tech[key]
                break
    if block is None:
        for key in ("blind_integrity", "integrity", "integrity_audit", "audit", "blind_integrity_audit"):
            if r2_provenance.get(key) is not None:
                block = r2_provenance[key]
                break

    checks: List[Dict[str, Any]] = []
    summary = ""
    extra: Dict[str, Any] = {}

    def add_item(item: Any) -> None:
        if isinstance(item, str):
            checks.append({"name": "check", "status": "NOT TESTED", "detail": item, "evidence": item, "notes": ""})
            return
        if not isinstance(item, dict):
            return
        passed = _to_bool(_pick(item, "passed", "pass", "ok", "result", "status"))
        if passed is True:
            st = "VERIFIED"
        elif passed is False:
            st = "FAILED"
        else:
            st = normalize_status(_pick(item, "status", "result"))
        ev = _pick(item, "evidence", "details", "detail", "description")
        notes = _pick(item, "notes", "note", "comment")
        if isinstance(ev, (dict, list)):
            ev = json.dumps(ev, ensure_ascii=False, default=str)
        if isinstance(notes, (dict, list)):
            notes = json.dumps(notes, ensure_ascii=False, default=str)
        checks.append({
            "name": str(_pick(item, "name", "check", "id", "title", "requirement", default="check")),
            "id": str(_pick(item, "id", "check_id", default="")),
            "status": st,
            "detail": str(ev or notes or ""),
            "evidence": str(ev or ""),
            "notes": str(notes or ""),
        })

    if isinstance(block, list):
        for item in block:
            add_item(item)
        summary = f"{len(checks)} integrity check(s) reported."
    elif isinstance(block, dict):
        summary = str(_pick(block, "audit_status", "summary", "conclusion", "verdict", "result", "status", default="") or "")
        for key in ("checks", "findings", "items", "audit", "gates", "checks_performed"):
            inner = block.get(key)
            if isinstance(inner, list):
                for item in inner:
                    add_item(item)
            elif isinstance(inner, dict):
                for k, v in inner.items():
                    if isinstance(v, dict):
                        vv = dict(v)
                        vv.setdefault("name", k)
                        add_item(vv)
                    elif isinstance(v, bool):
                        checks.append({"name": k, "id": "", "status": "VERIFIED" if v else "FAILED", "detail": "", "evidence": "", "notes": ""})
                    else:
                        checks.append({"name": k, "id": "", "status": "NOT TESTED", "detail": str(v), "evidence": str(v), "notes": ""})
        if not checks:
            for k, v in block.items():
                if k in {"audit_status", "summary", "conclusion", "result", "verdict", "status"}:
                    continue
                if isinstance(v, bool):
                    checks.append({"name": k, "id": "", "status": "VERIFIED" if v else "FAILED", "detail": "", "evidence": "", "notes": ""})
                elif isinstance(v, str):
                    checks.append({"name": k, "id": "", "status": "NOT TESTED", "detail": v, "evidence": v, "notes": ""})
        for key in ("forbidden_signals_found", "fixes_applied", "inference_input_contract", "audit_status", "notes"):
            if key in block:
                extra[key] = block[key]
    present = bool(block) or bool(tech)
    if not summary and checks:
        n_ok = sum(1 for c in checks if c["status"] == "VERIFIED")
        summary = f"{n_ok}/{len(checks)} integrity checks verified."
    return {
        "present": present,
        "checks": checks,
        "summary": summary,
        "raw": block if block is not None else tech,
        "audit_status": str(_pick(block, "audit_status", "status", "result", default="") or "") if isinstance(block, dict) else "",
        "forbidden_signals_found": _as_list(extra.get("forbidden_signals_found")) if extra else [],
        "fixes_applied": _as_list(extra.get("fixes_applied")) if extra else [],
        "inference_input_contract": extra.get("inference_input_contract") if extra else None,
        "reproducibility": _as_dict(tech.get("reproducibility")),
    }


def load_r2(base_dir: Optional[Any] = None, artifact_path: Optional[Any] = None) -> Dict[str, Any]:
    """Loads and normalizes outputs/mentor_demo/r2_benchmark_official.json.

    Pass artifact_path to load an alternate official/quick artifact (e.g. the
    quick diagnostic at outputs/mentor_demo/r2_benchmark_quick.json).
    """
    paths = artifact_paths(base_dir)
    if artifact_path is not None:
        paths["r2"] = Path(artifact_path)
    raw, error = _read_json(paths["r2"])
    out: Dict[str, Any] = {
        "present": False,
        "path": str(paths["r2"]),
        "rel_path": relpath(paths["r2"]),
        "raw": None,
        "error": error,
        "run_id": None,
        "mode": None,
        "generated_at_utc": None,
        "provenance": {},
        "dataset": {},
        "classification": {},
        "recovery": {},
        "topk": {},
        "captures": [],
        "artifacts": {},
        "integrity": {},
        "accuracy_curve": [],
        "accuracy_at_10": {},
        "per_mod_accuracy": [],
        "confusion": {"labels": [], "matrix": [], "normalized": []},
        "recovery_rows": [],
        "crc_curve": [],
        "topk": {"present": False},
        "examples": {},
        "raw_requirements": {},
        "limitations": [],
    }
    if not isinstance(raw, dict):
        if error:
            out["error"] = error
        return out
    out["present"] = True
    out["raw"] = raw
    out["error"] = None
    out["run_id"] = raw.get("run_id")
    out["mode"] = raw.get("mode") or raw.get("benchmark_mode") or raw.get("run_mode")
    out["generated_at_utc"] = raw.get("generated_at_utc") or raw.get("generated_utc") or raw.get("timestamp_utc") or raw.get("generated_at")
    prov = _first_dict(raw.get("provenance"), raw.get("benchmark_provenance"), raw.get("metadata"))
    out["provenance"] = prov
    if not out["generated_at_utc"]:
        out["generated_at_utc"] = _pick(prov, "timestamp_utc", "generated_at_utc", "timestamp", "generated_at")
    ds = _first_dict(raw.get("dataset"), raw.get("dataset_config"), raw.get("dataset_configuration"), raw.get("benchmark_dataset"))
    if "config" in ds and isinstance(ds["config"], dict):
        merged = dict(ds["config"])
        merged.update({k: v for k, v in ds.items() if k != "config"})
        ds = merged
    # Normalize the frozen official schema (dataset.n_captures, snr_levels_db, seed in provenance, ...)
    ds = dict(ds)
    ds.setdefault("total_captures", _pick(ds, "n_captures", "total", "captures", "n_total"))
    ds.setdefault("modulation_count", len(ds.get("modulations", [])) if isinstance(ds.get("modulations"), list) else _pick(ds, "n_modulations", "num_modulations"))
    ds.setdefault("snr_levels", _pick(ds, "snr_levels_db", "snr_levels", "snr_values", "snrs"))
    ds.setdefault("seed", _pick(ds, "seed", "random_seed") or prov.get("seed"))
    ds.setdefault("hash", _pick(ds, "dataset_hash", "dataset_hash_sha256", "hash") or prov.get("dataset_hash_sha256") or prov.get("dataset_hash"))
    ds.setdefault("config_hash", _pick(ds, "config_hash", "config_hash_sha256") or prov.get("config_hash_sha256") or prov.get("config_hash"))
    ds.setdefault("ground_truth_separated", bool(ds.get("ground_truth_path") and (ds.get("blind_manifest_path") or ds.get("captures_dir"))))
    teo = _as_dict(ds.get("train_eval_overlap"))
    if teo:
        ds["train_eval_disjoint"] = teo.get("verified")
        ds["train_eval_method"] = teo.get("method")
        ds["train_eval_overlap_count"] = teo.get("overlap_count")
    out["dataset"] = ds
    out["technical_evidence"] = _as_dict(raw.get("technical_evidence"))
    out["blind_integrity"] = _as_dict(raw.get("blind_integrity")) if isinstance(raw.get("blind_integrity"), dict) else raw.get("blind_integrity")
    out["classification"] = _first_dict(raw.get("classification"), raw.get("model_evaluation"), raw.get("evaluation"), raw.get("models"))
    out["recovery"] = _first_dict(raw.get("recovery"), raw.get("end_to_end_recovery"), raw.get("frame_recovery"), raw.get("crc"), raw.get("end_to_end"))
    topk_section = _first_dict(raw.get("topk"), raw.get("top_k"), raw.get("topk_comparison"), raw.get("candidate_recovery"))
    out["topk"] = topk_section or {}
    out["artifacts"] = _as_dict(raw.get("artifacts"))
    out["raw_requirements"] = _normalize_req_map(raw.get("requirements"))
    out["limitations"] = _as_list(raw.get("limitations"))
    out["integrity"] = _extract_integrity(raw, prov)

    # Captures (official: {total, rows, demo, ood_rows})
    caps_raw = None
    demo_block: Optional[Dict[str, Any]] = None
    for key in ("captures", "capture_results", "per_capture", "capture_rows", "rows", "results"):
        if raw.get(key) is not None:
            caps_raw = raw[key]
            break
    if caps_raw is None and isinstance(raw.get("detailed_captures"), list):
        caps_raw = raw["detailed_captures"]
    if isinstance(caps_raw, dict):
        if isinstance(caps_raw.get("demo"), dict):
            demo_block = caps_raw["demo"]
        out["captures_total"] = _to_int(_pick(caps_raw, "total", "n", "count"))
        inner = _pick(caps_raw, "rows", "captures", "items", "results", "per_capture", "data")
        if isinstance(inner, list):
            caps_raw = inner
        elif caps_raw and all(isinstance(v, dict) for v in caps_raw.values()):
            caps_raw = [dict(v, capture_id=k) if "capture_id" not in v else v for k, v in caps_raw.items()]
    captures = [_normalize_capture_row(c, i) for i, c in enumerate(caps_raw or []) if isinstance(c, dict)]
    out["captures"] = captures
    out["captures_demo"] = demo_block or {}

    # Sections
    curve = _extract_accuracy_curve(out["classification"], raw)
    out["accuracy_curve"] = curve
    out["accuracy_at_10"] = _find_accuracy_at_10(out["classification"], raw, curve, captures)
    # Per-model accuracy at SNR >= 10 dB (official classification.snr_ge_10.{fusion,resnet1d,spectrogram_cnn})
    snr10 = _as_dict(out["classification"].get("snr_ge_10"))
    acc10_models: Dict[str, Any] = {}
    for key, aliases in (
        ("1d", ("resnet1d", "resnet_1d", "1d", "model_1d")),
        ("2d", ("spectrogram_cnn", "spectrogram_2d", "cnn_2d", "2d", "model_2d")),
        ("fusion", ("fusion", "ensemble")),
    ):
        for alias in aliases:
            block = snr10.get(alias)
            if isinstance(block, dict):
                acc10_models[key] = {
                    "correct": _to_int(_pick(block, "correct", "correct_count")),
                    "evaluated": _to_int(_pick(block, "evaluated", "total", "denominator", "n")),
                    "accuracy_pct": _to_percent(_pick(block, "accuracy_pct", "accuracy", "acc", "rate")),
                    "status": str(_pick(block, "status", default="") or ""),
                }
                break
    out["accuracy_at_10_models"] = acc10_models
    out["accuracy_at_10_top3"] = _to_percent(_pick(snr10.get("fusion_top3", {}), "accuracy_pct", "accuracy")) if isinstance(snr10.get("fusion_top3"), dict) else None
    out["per_mod_accuracy"] = _extract_per_mod_accuracy(out["classification"], raw)
    out["confusion"] = _extract_confusion(out["classification"], raw)
    out["recovery_rows"] = _extract_recovery_rows(out["recovery"], raw, captures)
    # Top-1 per-mod rows (for Top-1 vs Top-K comparison fallback)
    rec12 = _as_dict(_pick(out["recovery"], "snr_ge_12", "snr_ge_12_db", "at_12_db"))
    top1_rows_raw = rec12.get("by_modulation_top1")
    if isinstance(top1_rows_raw, list):
        out["recovery_rows_top1"] = [_normalize_recovery_row(r) for r in top1_rows_raw if isinstance(r, dict)]
    else:
        out["recovery_rows_top1"] = []
    out["crc_curve"] = _extract_crc_curve(out["recovery"], raw, captures)
    out["topk"] = _extract_topk(topk_section, raw, captures, out["recovery"])
    out["examples"] = _extract_examples(raw, captures, demo_block=demo_block)

    # Extra top-level classification scalars
    cls = out["classification"]
    mf1 = _pick(cls, "macro_f1", "f1_macro", "macro_f1_score")
    if isinstance(mf1, dict):
        mf1 = _pick(mf1, "fusion_pct", "fusion", "1d_pct", "1d", "2d_pct", "2d", "resnet1d", "spectrogram_cnn")
    out["macro_f1"] = _to_float(mf1) or _to_float(_pick(raw, "macro_f1", "f1_macro"))
    top3_blk = _pick(cls, "top3_overall", "top_3_overall")
    if isinstance(top3_blk, dict):
        out["top3_accuracy"] = _to_percent(_pick(top3_blk, "accuracy_pct", "accuracy", "top3_pct"))
        out["top3"] = top3_blk
    else:
        out["top3_accuracy"] = _to_percent(_pick(cls, "top3_accuracy", "top_3_accuracy", "top3", "top_3", "top3_acc")) or _to_percent(_pick(raw, "top3_accuracy", "top_3_accuracy"))
    top1_blk = _pick(cls, "top1_overall", "top_1_overall", "overall")
    if isinstance(top1_blk, dict):
        out["overall_accuracy"] = _to_percent(_pick(top1_blk, "accuracy_pct", "accuracy", "top1_pct"))
        out["top1_overall"] = top1_blk
        out["accuracy_at_10"].setdefault("correct", out["accuracy_at_10"].get("correct"))
    out["overall_accuracy"] = out.get("overall_accuracy") or _to_percent(_pick(cls, "overall_accuracy", "top1_accuracy", "accuracy", "overall_top1_accuracy")) or _to_percent(_pick(raw, "overall_accuracy", "top1_accuracy"))
    out["classification_target"] = _to_percent(_pick(cls.get("snr_ge_10", {}) if isinstance(cls.get("snr_ge_10"), dict) else {}, "target_pct", "target")) or _to_percent(_pick(cls, "target", "target_pct", "accuracy_target")) or 90.0
    out["recovery_target"] = _to_percent(_pick(out["recovery"], "target", "target_pct", "crc_target", "threshold")) or _to_percent(_pick(rec12, "target_pct", "target")) or 80.0
    out["recovery_denominator_policy"] = _pick(out["recovery"], "denominator_policy", "path", "ground_truth_usage")
    out["recovery_path"] = _pick(out["recovery"], "path", "evidence_beam")
    out["false_positives"] = _as_dict(_pick(out["recovery"], "false_positives"))
    # Recovery overall (snr_ge_12 block carries overall_crc_rate_pct etc.)
    rec_overall = _first_dict(
        rec12, out["recovery"].get("overall"), out["recovery"].get("overall_at_12"),
        out["recovery"].get("summary"), raw.get("recovery_overall"),
    )
    out["recovery_overall"] = _normalize_recovery_row(rec_overall) if rec_overall else {}
    # Artifact path checks
    out["artifact_files"] = list_artifact_files(paths["dir"])

    # Quick-vs-official marker
    mode_l = str(out["mode"] or "").lower()
    out["is_official"] = (
        ("official" in mode_l)
        or (raw.get("official") is True)
        or (raw.get("is_official") is True)
        or (raw.get("is_official_evidence") is True)
    )
    out["is_quick"] = (
        ("quick" in mode_l)
        or (raw.get("quick") is True)
        or (raw.get("diagnostic") is True)
        or ("diagnostic" in mode_l)
        or (raw.get("is_official_evidence") is False)
    )
    if out["is_quick"] and raw.get("is_official_evidence") is False:
        out["is_official"] = False
    if not out["mode"]:
        out["mode"] = "official" if out["is_official"] else ("quick" if out["is_quick"] else "unknown")

    # Curated examples in capture rows: capture ids of curated fields
    return out


QUICK_ARTIFACT_NAME = "r2_benchmark_quick.json"


def quick_artifact_path(base_dir: Optional[Any] = None) -> Path:
    """Canonical quick diagnostic artifact path (r2 writes it under quick/)."""
    d = Path(base_dir) if base_dir else ARTIFACT_DIR
    candidates = [d / "quick" / QUICK_ARTIFACT_NAME, d / QUICK_ARTIFACT_NAME]
    for c in candidates:
        if c.is_file():
            return c
    return candidates[0]


def load_r2_quick(base_dir: Optional[Any] = None) -> Dict[str, Any]:
    """Loads the quick diagnostic artifact; returns present=False when absent."""
    qp = quick_artifact_path(base_dir)
    if not qp.is_file():
        return {
            "present": False, "path": str(qp), "rel_path": relpath(qp),
            "error": f"quick diagnostic artifact not generated yet: {relpath(qp)}",
        }
    return load_r2(base_dir=base_dir, artifact_path=qp)


# ---------------------------------------------------------------------------
# R2 derived status helper (used only if requirements.json is absent)
# ---------------------------------------------------------------------------

def r2_derived_statuses(r2: Optional[Dict[str, Any]]) -> Dict[str, str]:
    if not r2 or not r2.get("present"):
        return {rid: "NOT TESTED" for rid in ("R2.1", "R2.2", "R2.3", "R2.4")}
    ds = r2.get("dataset", {})
    prov = r2.get("provenance", {})
    total = _to_int(_pick(ds, "total_captures", "n_captures", "n_signal_captures", "total", "num_captures", "captures")) or len(r2.get("captures", []))
    mods = ds.get("modulations")
    n_mods = len(mods) if isinstance(mods, list) else (_to_int(_pick(ds, "modulation_count", "n_modulations", "num_modulations")) or 0)
    snrs = ds.get("snr_levels") or ds.get("snr_levels_db") or ds.get("snr_values") or ds.get("snrs")
    snr_min = min([_to_float(x) for x in snrs if _to_float(x) is not None], default=None) if isinstance(snrs, list) else None
    snr_max = max([_to_float(x) for x in snrs if _to_float(x) is not None], default=None) if isinstance(snrs, list) else None
    seed = ds.get("seed") if ds.get("seed") is not None else prov.get("seed")
    statuses: Dict[str, str] = {}
    if total >= 300 and n_mods >= 8 and snr_min is not None and snr_min <= 0 and snr_max is not None and snr_max >= 20 and seed is not None:
        statuses["R2.1"] = "VERIFIED"
    elif total > 0 or n_mods > 0:
        statuses["R2.1"] = "PARTIAL"
    else:
        statuses["R2.1"] = "NOT TESTED"
    acc = r2.get("accuracy_at_10", {})
    curve = r2.get("accuracy_curve", [])
    if acc.get("accuracy_pct") is None:
        statuses["R2.2"] = "NOT TESTED"
    elif acc.get("pass") and curve:
        statuses["R2.2"] = "VERIFIED"
    elif acc.get("pass"):
        statuses["R2.2"] = "PARTIAL"  # target met but curve missing
    else:
        statuses["R2.2"] = "FAILED"
    rows = r2.get("recovery_rows", [])
    if not rows:
        statuses["R2.3"] = "NOT TESTED"
    elif rows and all(r.get("pass") for r in rows) and all(r.get("crc_rate") is not None for r in rows):
        statuses["R2.3"] = "VERIFIED"
    elif any(r.get("pass") for r in rows):
        statuses["R2.3"] = "PARTIAL"
    else:
        statuses["R2.3"] = "FAILED"
    tk = r2.get("topk", {})
    if not tk.get("present") or tk.get("improvement_pp") is None:
        statuses["R2.4"] = "NOT TESTED"
    elif tk.get("improvement_pp", 0) > 0:
        statuses["R2.4"] = "VERIFIED"
    else:
        # Comparison was measured, but the Top-K beam did not improve CRC pass rate.
        statuses["R2.4"] = "PARTIAL"
    return statuses


# ---------------------------------------------------------------------------
# Local capture discovery for the R1 source selector
# ---------------------------------------------------------------------------

R1_SOURCE_TYPE_OPTIONS = [
    ("LIVE SDR", "LIVE SDR"),
    ("RECORDED OTA REPLAY", "RECORDED OTA REPLAY"),
    ("IQ FILE", "IQ FILE"),
    ("WAV FILE", "WAV FILE"),
    ("SIGMF CAPTURE", "SIGMF CAPTURE"),
    ("SYNTHETIC TEST CAPTURE", "SYNTHETIC TEST CAPTURE"),
]

_CAPTURE_SUFFIXES = {".wav", ".iq", ".bin", ".cf32", ".cs16", ".cu8", ".npy", ".sigmf-data", ".sigmf-meta"}


def _capture_from_manifest_entry(entry: Dict[str, Any], slot: Optional[str] = None) -> Optional[Dict[str, Any]]:
    p = _pick(entry, "path", "file", "local_path", "local_file", "filename")
    src_url = _pick(entry, "source_url", "url", "download_url", "origin_url")
    if not p and not src_url:
        return None
    name = _pick(entry, "name", "label", "title", "filename") or (Path(str(p)).name if p else "capture")
    cid = _pick(entry, "source_id", "id", "capture_id", "slot") or (Path(str(p)).stem if p else name)
    slot_v = slot or _pick(entry, "transmission_slot", "slot", "role")
    slot_v = str(slot_v).strip().upper() if slot_v is not None else None
    if slot_v not in {"A", "B", "C"}:
        slot_v = None
    return {
        "source_id": str(cid),
        "label": str(name),
        "path": str(p) if p else None,
        "slot": slot_v,
        "classification": "RECORDED OTA REPLAY",
        "source_type": "RECORDED OTA REPLAY",
        "sample_rate_hz": _to_float(_pick(entry, "sample_rate_hz", "sample_rate", "fs")),
        "center_freq_hz": _to_float(_pick(entry, "center_freq_hz", "center_frequency_hz", "center_freq", "frequency_hz")),
        "duration_s": _to_float(_pick(entry, "duration_s", "duration")),
        "samples": _to_int(_pick(entry, "samples", "sample_count", "num_samples")),
        "source_url": src_url,
        "provenance": _as_dict(entry.get("provenance")),
        "raw": entry,
        "origin": "manifest",
    }


def discover_ota_captures() -> List[Dict[str, Any]]:
    """Discovers declared OTA captures from recordings/ota/manifest.json and files on disk."""
    found: List[Dict[str, Any]] = []
    rec_dir = REPO_ROOT / "recordings" / "ota"
    manifest_candidates = [rec_dir / "manifest.json", REPO_ROOT / "recordings" / "ota" / "ota_manifest.json"]
    for mf in manifest_candidates:
        if not mf.is_file():
            continue
        try:
            data = json.loads(mf.read_text(encoding="utf-8"))
        except Exception:
            continue
        entries: List[Any] = []
        if isinstance(data, dict):
            for key in ("recordings", "files", "captures", "entries", "items", "sources"):
                if isinstance(data.get(key), list):
                    entries = data[key]
                    break
            if not entries and isinstance(data.get("transmission_slots"), dict):
                for slot, sid in data["transmission_slots"].items():
                    for key in ("recordings", "files", "captures", "entries", "items", "sources"):
                        for ent in data.get(key, []) if isinstance(data.get(key), list) else []:
                            if isinstance(ent, dict) and str(_pick(ent, "source_id", "id", "capture_id")) == str(sid):
                                ent = dict(ent)
                                ent["transmission_slot"] = slot
                                entries.append(ent)
        elif isinstance(data, list):
            entries = data
        for ent in entries:
            if not isinstance(ent, dict):
                continue
            cap = _capture_from_manifest_entry(ent)
            if cap:
                found.append(cap)
        if found:
            break
    # Supplement with files in recordings/ota (final recordings, not _downloads)
    if rec_dir.is_dir():
        known_paths = {str(resolve_path(c["path"]).resolve()) for c in found if c.get("path") and resolve_path(c["path"])}
        for p in sorted(rec_dir.rglob("*")):
            if not p.is_file() or "_downloads" in p.parts or p.name == "manifest.json":
                continue
            if p.suffix.lower() not in _CAPTURE_SUFFIXES:
                continue
            if str(p.resolve()) in known_paths:
                continue
            found.append({
                "source_id": p.stem,
                "label": p.name,
                "path": str(p),
                "slot": None,
                "classification": "RECORDED OTA REPLAY",
                "source_type": "RECORDED OTA REPLAY",
                "sample_rate_hz": None,
                "center_freq_hz": None,
                "duration_s": None,
                "samples": None,
                "origin": "recording_file",
            })
    # Assign slots for entries missing one (first 3 by name)
    used_slots = {c.get("slot") for c in found if c.get("slot")}
    for c in found:
        if not c.get("slot"):
            for slot in ("A", "B", "C"):
                if slot not in used_slots:
                    c["slot"] = slot
                    used_slots.add(slot)
                    break
    found.sort(key=lambda c: (str(c.get("slot") or "Z"), str(c.get("label") or "")))
    return found


def discover_capture_files(category: str) -> List[Dict[str, Any]]:
    """Discovers local captures for the selected R1 source category.

    Synthetic test captures are always clearly labelled and kept separate from
    real recorded OTA captures.
    """
    cat = str(category or "").upper()
    out: List[Dict[str, Any]] = []
    if "OTA" in cat or "RECORD" in cat:
        return discover_ota_captures()
    if "SYNTH" in cat:
        dirs = [REPO_ROOT / "full_verification_suite", REPO_ROOT / "test_signals"]
        for d in dirs:
            if not d.is_dir():
                continue
            for p in sorted(d.iterdir()):
                if p.is_file() and p.suffix.lower() in {".wav", ".iq", ".sigmf-data", ".sigmf-meta", ".bin"}:
                    out.append({
                        "source_id": p.stem,
                        "label": f"{p.name} (SYNTHETIC TEST CAPTURE — not real OTA)",
                        "path": str(p),
                        "classification": "SYNTHETIC TEST CAPTURE",
                        "source_type": "SYNTHETIC TEST CAPTURE",
                        "origin": "synthetic_test_file",
                        "slot": None,
                    })
        out.sort(key=lambda c: str(c.get("label")))
        return out[:40]
    # IQ / WAV / SIGMF
    patterns = {
        "IQ": {".iq", ".bin", ".cf32", ".cs16", ".cu8", ".npy"},
        "WAV": {".wav"},
        "SIGMF": {".sigmf-data", ".sigmf-meta"},
    }
    allowed = set()
    if "SIGMF" in cat:
        allowed = patterns["SIGMF"]
    elif "WAV" in cat:
        allowed = patterns["WAV"]
    else:
        allowed = patterns["IQ"]
    search_dirs = [REPO_ROOT / "test_signals", REPO_ROOT / "full_verification_suite", REPO_ROOT / "recordings" / "ota", REPO_ROOT / "fixtures", REPO_ROOT / "datasets"]
    seen: set = set()
    for d in search_dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.rglob("*")):
            if not p.is_file() or "_downloads" in p.parts or "__pycache__" in p.parts:
                continue
            if p.suffix.lower() not in allowed:
                continue
            if p.suffix.lower() == ".sigmf-meta":
                # Only list the data file if a sibling exists; meta alone is not a capture input
                data_sibling = p.with_name(p.name.replace(".sigmf-meta", ".sigmf-data"))
                if data_sibling.is_file():
                    continue
            rp = str(p.resolve())
            if rp in seen:
                continue
            seen.add(rp)
            is_synth = "full_verification_suite" in p.parts or "test_signals" in p.parts
            classification = "SYNTHETIC TEST CAPTURE" if is_synth else cat
            label = p.name + (" [SYNTHETIC TEST CAPTURE]" if is_synth else "")
            out.append({
                "source_id": p.stem,
                "label": label,
                "path": str(p),
                "classification": classification,
                "source_type": cat,
                "origin": "file",
                "slot": None,
                "is_synthetic": is_synth,
            })
    out.sort(key=lambda c: (0 if c.get("is_synthetic") else 1, str(c.get("label"))))
    return out[:80]


def discover_live_sdr_hint(base_dir: Optional[Any] = None) -> Dict[str, Any]:
    """Reads live-SDR availability hints from startup_validation.json / r1 artifact (read-only)."""
    out = {"available": False, "rtl_sdr": None, "kiwisdr": None, "note": ""}
    sv_path = Path(base_dir) / "startup_validation.json" if base_dir else ARTIFACT_DIR / "startup_validation.json"
    if sv_path.is_file():
        try:
            sv = json.loads(sv_path.read_text(encoding="utf-8"))
            sdr = _as_dict(sv.get("sdr"))
            out["rtl_sdr"] = sdr.get("rtlsdr_python_module")
            out["hardware_verified"] = sdr.get("hardware_verified")
            out["note"] = str(sdr.get("note") or "")
            out["available"] = bool(sdr.get("hardware_verified"))
        except Exception:
            pass
    return out


def discover_extras(base_dir: Optional[Any] = None) -> Dict[str, Any]:
    """Auxiliary files the Evidence view can reference (integrity audit, startup validation)."""
    base = REPO_ROOT
    out: Dict[str, Any] = {
        "integrity_audit_md": None,
        "startup_validation": relpath(ARTIFACT_DIR / "startup_validation.json") if (ARTIFACT_DIR / "startup_validation.json").is_file() else None,
        "r1_manifest": None,
        "r2_readme": None,
    }
    for rel in ("docs/mentor_demo/R2_INTEGRITY_AUDIT.md", "docs/mentor_demo/INTEGRITY_AUDIT.md", "docs/mentor_demo/R2_integrity_audit.md"):
        p = base / rel
        if p.is_file():
            out["integrity_audit_md"] = rel
            break
    mp = base / "recordings" / "ota" / "manifest.json"
    if mp.is_file():
        out["r1_manifest"] = relpath(mp)
    return out
