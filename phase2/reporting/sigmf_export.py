"""
SigMF-compatible metadata and I/Q data exporter/loader (R3).
Produces standard <stem>.sigmf-meta (JSON) + <stem>.sigmf-data (cf32_le).
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np


def export_sigmf(
    iq_data: np.ndarray,
    sample_rate: float,
    pipeline_result: Dict[str, Any],
    out_dir: str | Path,
    stem: str,
    author: str = "ASTRA Analyst",
) -> Dict[str, str]:
    """Exports I/Q capture and ASTRA recovery results in SigMF v1.2 format."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    safe_stem = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in stem).strip("._") or "capture"
    data_file = out_path / f"{safe_stem}.sigmf-data"
    meta_file = out_path / f"{safe_stem}.sigmf-meta"

    iq_c64 = np.asarray(iq_data, dtype="<c8")
    raw_bytes = iq_c64.tobytes()
    data_file.write_bytes(raw_bytes)
    sha512_hex = hashlib.sha512(raw_bytes).hexdigest()

    final = pipeline_result.get("final") or {}
    stages = pipeline_result.get("stages") or {}
    sync_info = stages.get("synchronization") or {}
    val_info = stages.get("validation") or {}
    pay_info = stages.get("payload") or {}
    bt_info = stages.get("bitstream_transformer") or {}

    mod = str(final.get("modulation") or stages.get("modulation", {}).get("predicted", "UNKNOWN"))
    baud = float(final.get("symbol_rate_hz") or stages.get("symbol_rate", {}).get("estimated_hz", 0.0) or 0.0)
    cfo_hz = float(sync_info.get("cfo_hz", 0.0) or 0.0)
    center_freq_hz = float(pipeline_result.get("center_frequency_hz", 0.0) or 0.0)
    crc_passed = bool(val_info.get("passed", False))

    annotations: List[Dict[str, Any]] = [
        {
            "core:sample_start": 0,
            "core:sample_count": int(len(iq_c64)),
            "core:label": f"{mod} @ {baud:.1f} Bd | CRC={'PASS' if crc_passed else 'FAIL'}",
            "core:comment": (
                f"ASTRA blind recovery: mod={mod}, baud={baud:.2f} Hz, "
                f"cfo={cfo_hz:+.2f} Hz, confidence={final.get('overall_confidence', 0.0)}"
            ),
            "astra:modulation": mod,
            "astra:symbol_rate_hz": baud,
            "astra:cfo_hz": cfo_hz,
            "astra:crc_passed": crc_passed,
        }
    ]

    for reg in (bt_info.get("regions") or [])[:16]:
        annotations.append({
            "core:sample_start": 0,
            "core:sample_count": int(len(iq_c64)),
            "core:label": f"bitstream:{reg.get('type', 'REGION')} [{reg.get('start', 0)}..{reg.get('end', 0)}]",
            "astra:bit_start": int(reg.get("start", 0)),
            "astra:bit_end": int(reg.get("end", 0)),
            "astra:region_confidence": float(reg.get("confidence", 0.0)),
        })

    meta = {
        "global": {
            "core:datatype": "cf32_le",
            "core:sample_rate": float(sample_rate),
            "core:version": "1.2.0",
            "core:num_channels": 1,
            "core:sha512": sha512_hex,
            "core:author": author,
            "core:description": f"ASTRA Phase-2 blind recovery capture ({safe_stem})",
            "core:extensions": [
                {"name": "astra", "version": "2.0.0", "optional": True}
            ],
            "astra:recovery": {
                "source_name": pipeline_result.get("source_name", safe_stem),
                "status": final.get("status", "UNKNOWN"),
                "overall_confidence": float(final.get("overall_confidence", 0.0)),
                "modulation": mod,
                "symbol_rate_hz": baud,
                "cfo_hz": cfo_hz,
                "crc_passed": crc_passed,
                "payload_hex_preview": str(pay_info.get("hex_preview", ""))[:128],
                "exported_at_utc": datetime.now(timezone.utc).isoformat(),
            },
        },
        "captures": [
            {
                "core:sample_start": 0,
                "core:datetime": datetime.now(timezone.utc).isoformat(),
                # SigMF core:frequency is the RF center; 0 means baseband/unknown.
                "core:frequency": center_freq_hz,
                "astra:center_frequency_hz": center_freq_hz,
            }
        ],
        "annotations": annotations,
    }

    meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return {
        "sigmf_meta": str(meta_file),
        "sigmf_data": str(data_file),
    }


def load_sigmf(meta_path: str | Path) -> Tuple[np.ndarray, float, Dict[str, Any]]:
    """Reopens a SigMF capture (.sigmf-meta + .sigmf-data) and verifies schema."""
    mpath = Path(meta_path)
    if not mpath.exists():
        raise FileNotFoundError(f"SigMF metadata not found: {mpath}")

    meta = json.loads(mpath.read_text(encoding="utf-8"))
    g = meta.get("global", {})
    if "core:datatype" not in g or "core:sample_rate" not in g:
        raise ValueError("Invalid SigMF metadata: missing core:datatype or core:sample_rate")

    dpath = mpath.with_suffix(".sigmf-data")
    if not dpath.exists():
        raise FileNotFoundError(f"SigMF data file not found: {dpath}")

    dtype_str = g["core:datatype"]
    np_dtype = np.dtype("<c8") if dtype_str == "cf32_le" else np.dtype("<c16")
    iq = np.frombuffer(dpath.read_bytes(), dtype=np_dtype).astype(np.complex64)
    return iq, float(g["core:sample_rate"]), meta
