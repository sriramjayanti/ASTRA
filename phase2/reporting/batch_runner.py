"""
ASTRA Phase-2 R3: Batch Folder Processor (50+ captures -> Summary Table + SigMF).
"""

from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from jinja2 import Template

from astra_cli.analyze import load_iq_file, run_full_pipeline
from .report_generator import export_analyst_report
from .sigmf_export import export_sigmf, load_sigmf
from .r2_fallback import recover_with_r2

SUPPORTED_EXTS = {".iq", ".npy", ".wav", ".sigmf-meta"}

_BATCH_HTML = Template("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>ASTRA Batch Summary ({{ count }} Captures)</title>
<style>
  body { font-family: 'Segoe UI', Arial, sans-serif; background: #F7F8FA; color: #1E293B; margin: 24px; }
  h1 { color: #0B3D60; margin-bottom: 4px; }
  .meta { color: #64748B; font-size: 13px; margin-bottom: 16px; }
  table { width: 100%; border-collapse: collapse; font-size: 13px; background: #FFFFFF; }
  th, td { border: 1px solid #E2E8F0; padding: 7px 9px; text-align: left; }
  th { background: #E8F1F8; color: #1E4E79; }
  tr:nth-child(even) { background: #F8FAFC; }
  .pass { color: #2E6F40; font-weight: bold; }
  .fail { color: #9A3B36; font-weight: bold; }
</style>
</head>
<body>
  <h1>ASTRA Batch Processing Summary</h1>
  <div class="meta">Processed: <strong>{{ count }}</strong> captures | Total time: {{ elapsed_s }}s | CRC Pass: {{ crc_pass_count }}/{{ count }}</div>
  <table>
    <thead>
      <tr>
        <th>#</th><th>File</th><th>Modulation</th><th>Conf</th><th>Symbol Rate (Hz)</th>
        <th>CFO (Hz)</th><th>SNR (dB)</th><th>CRC Status</th><th>Status</th><th>Latency (s)</th>
      </tr>
    </thead>
    <tbody>
      {% for r in rows %}
      <tr>
        <td>{{ r.index }}</td>
        <td>{{ r.filename }}</td>
        <td>{{ r.modulation }}</td>
        <td>{{ r.confidence }}</td>
        <td>{{ r.symbol_rate_hz }}</td>
        <td>{{ r.cfo_hz }}</td>
        <td>{{ r.snr_db }}</td>
        <td class="{{ 'pass' if r.crc_passed else 'fail' }}">{{ r.crc_status.replace('_', ' ') }}</td>
        <td>{{ r.status }}</td>
        <td>{{ r.elapsed_s }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
</body>
</html>
""")


def _load_any_capture(path: Path):
    if path.name.endswith(".sigmf-meta"):
        iq, fs, _ = load_sigmf(path)
        return iq, fs
    return load_iq_file(path)


def run_batch_folder(
    input_dir: str | Path,
    output_dir: str | Path,
    limit: Optional[int] = None,
    fast_triage: bool = True,
    export_reports: bool = False,
    export_sigmf_files: bool = True,
    progress_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
    deep_recovery: bool = False,
) -> Dict[str, Any]:
    """Processes a folder of captures (e.g., 50 files) and emits CSV/JSON/HTML summary tables."""
    in_path = Path(input_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    sigmf_dir = out_path / "sigmf"
    report_dir = out_path / "reports"

    files = sorted(
        p for p in in_path.iterdir()
        if p.is_file() and (p.suffix.lower() in SUPPORTED_EXTS or p.name.endswith(".sigmf-meta"))
    )
    if limit is not None and limit > 0:
        files = files[:limit]

    t_start = time.perf_counter()
    rows: List[Dict[str, Any]] = []
    for idx, fpath in enumerate(files, start=1):
        t0 = time.perf_counter()
        try:
            iq, fs = _load_any_capture(fpath)
            res = run_full_pipeline(
                iq_data=iq,
                sample_rate=float(fs),
                source_name=fpath.name,
                top_k=5,
                device="auto",
                fast_triage=fast_triage,
                max_downstream_seconds=2.5 if fast_triage else 6.0,
            )
            final = res.get("final") or {}
            stages = res.get("stages") or {}
            mod = str(final.get("modulation") or stages.get("modulation", {}).get("predicted", "UNKNOWN"))
            conf = float(final.get("overall_confidence", 0.0) or 0.0)
            baud = float(final.get("symbol_rate_hz") or stages.get("symbol_rate", {}).get("estimated_hz", 0.0) or 0.0)
            cfo = float(stages.get("synchronization", {}).get("cfo_hz", 0.0) or 0.0)
            snr = float(stages.get("ingestion", {}).get("snr_est_db", 0.0) or 0.0)
            if snr <= 0.0:
                try:
                    from phase2.investigation.engine import SignalInvestigationEngine

                    snr = float(SignalInvestigationEngine().estimate_spectral_metrics(iq, float(fs)).get("snr_db", 0.0))
                except Exception:
                    snr = 0.0
            crc_ok = bool(stages.get("validation", {}).get("passed", False))
            crc_status = str(stages.get("validation", {}).get("crc_status") or ("CRC_PASS" if crc_ok else "CRC_FAIL"))
            status = str(final.get("status", "UNKNOWN"))
            recovery_method = "legacy_fast_path"

            # R2 Top-K evidence-beam fallback: only when the fast path produced
            # no CRC-valid frame.  A fallback pass is accepted only on its own
            # CRC-validated payload.  This gives the GUI batch the same stronger
            # blind search that the R2 benchmark uses.
            if deep_recovery and not crc_ok:
                try:
                    fallback = recover_with_r2(iq, float(fs), fpath.name, capture_id=fpath.stem)
                except Exception:
                    fallback = None
                if fallback is not None:
                    fb_final = fallback.get("final") or {}
                    fb_stages = fallback.get("stages") or {}
                    fb_crc = bool((fb_stages.get("validation") or {}).get("passed", False))
                    if fb_crc:
                        res = fallback
                        final = fb_final
                        stages = fb_stages
                        mod = str(final.get("modulation") or stages.get("modulation", {}).get("predicted", "UNKNOWN"))
                        conf = float(final.get("overall_confidence", 0.0) or 0.0)
                        baud = float(final.get("symbol_rate_hz") or stages.get("symbol_rate", {}).get("estimated_hz", 0.0) or 0.0)
                        cfo = float(stages.get("synchronization", {}).get("cfo_hz", 0.0) or 0.0)
                        snr = float(stages.get("ingestion", {}).get("snr_est_db", 0.0) or 0.0)
                        crc_ok = fb_crc
                        crc_status = str((stages.get("validation") or {}).get("crc_status") or "CRC_PASS")
                        status = str(final.get("status", "VERIFIED"))
                        recovery_method = "r2_topk_fallback"

            sigmf_paths = {}
            if export_sigmf_files:
                sigmf_paths = export_sigmf(iq, fs, res, sigmf_dir, fpath.stem)
            if export_reports:
                export_analyst_report(iq, fs, res, report_dir, fpath.stem, formats=("html", "pdf"))

            rows.append({
                "index": idx,
                "filename": fpath.name,
                "modulation": mod,
                "confidence": round(conf, 4),
                "symbol_rate_hz": round(baud, 2),
                "cfo_hz": round(cfo, 2),
                "snr_db": round(snr, 2),
                "crc_passed": crc_ok,
                "crc_status": crc_status,
                "status": status,
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "recovery_method": recovery_method,
                "sigmf_meta": sigmf_paths.get("sigmf_meta", ""),
                "error": "",
            })
            if progress_callback is not None:
                try:
                    progress_callback(rows[-1])
                except Exception:
                    pass
        except Exception as exc:
            rows.append({
                "index": idx,
                "filename": fpath.name,
                "modulation": "ERROR",
                "confidence": 0.0,
                "symbol_rate_hz": 0.0,
                "cfo_hz": 0.0,
                "snr_db": 0.0,
                "crc_passed": False,
                "crc_status": "CRC_UNAVAILABLE",
                "status": "ERROR",
                "elapsed_s": round(time.perf_counter() - t0, 3),
                "recovery_method": "error",
                "sigmf_meta": "",
                "error": str(exc),
            })
            if progress_callback is not None:
                try:
                    progress_callback(rows[-1])
                except Exception:
                    pass

    total_elapsed = round(time.perf_counter() - t_start, 2)
    crc_pass_count = sum(1 for r in rows if r["crc_passed"])

    csv_file = out_path / "batch_summary.csv"
    fieldnames = ["index", "filename", "modulation", "confidence", "symbol_rate_hz", "cfo_hz", "snr_db", "crc_passed", "crc_status", "status", "elapsed_s", "recovery_method", "sigmf_meta", "error"]
    with csv_file.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    json_file = out_path / "batch_summary.json"
    summary_obj = {
        "count": len(rows),
        "crc_pass_count": crc_pass_count,
        "elapsed_s": total_elapsed,
        "rows": rows,
    }
    json_file.write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")

    html_file = out_path / "batch_summary.html"
    html_file.write_text(
        _BATCH_HTML.render(count=len(rows), elapsed_s=total_elapsed, crc_pass_count=crc_pass_count, rows=rows),
        encoding="utf-8",
    )

    return {
        "count": len(rows),
        "crc_pass_count": crc_pass_count,
        "elapsed_s": total_elapsed,
        "csv_path": str(csv_file),
        "json_path": str(json_file),
        "html_path": str(html_file),
        "rows": rows,
    }
