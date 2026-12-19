"""
ASTRA Phase-2 R3: Analyst Report & Explainability Export (HTML + PDF).
Includes:
  - Spectrum (PSD) and Constellation plots
  - Chosen parameters & confidence breakdown
  - Candidate comparison with explicit rejection reasons
  - Recovered payload with detected structure (Sync, Header, Payload, CRC)
"""

from __future__ import annotations

import base64
import io
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from jinja2 import Template
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


_HTML_TEMPLATE = Template("""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>ASTRA Analyst Report — {{ title }}</title>
<style>
  body { font-family: 'Segoe UI', Arial, sans-serif; background: #F7F8FA; color: #1E293B; margin: 28px; line-height: 1.45; }
  h1 { color: #0B3D60; margin-bottom: 4px; }
  h2 { color: #1E4E79; border-bottom: 1px solid #E2E8F0; padding-bottom: 4px; margin-top: 24px; }
  .meta { color: #64748B; font-size: 13px; margin-bottom: 18px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
  .card { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 8px; padding: 12px 14px; }
  .k { font-size: 11px; color: #64748B; text-transform: uppercase; letter-spacing: 0.8px; }
  .v { font-size: 18px; font-weight: 700; color: #0F172A; margin-top: 4px; }
  .pass { color: #2E6F40; }
  .fail { color: #9A3B36; }
  .plots { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; margin-top: 12px; }
  .plots img { width: 100%; border-radius: 8px; border: 1px solid #E2E8F0; background: #FFFFFF; }
  .caption { color: #64748B; font-size: 12px; line-height: 1.45; margin-top: 6px; }
  .caption b { color: #334155; }
  table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 13px; }
  th, td { border: 1px solid #E2E8F0; padding: 8px 10px; text-align: left; }
  th { background: #E8F1F8; color: #1E4E79; }
  tr:nth-child(even) { background: #F8FAFC; }
  code { background: #F1F5F9; padding: 2px 6px; border-radius: 4px; color: #0B3D60; word-break: break-all; }
</style>
</head>
<body>
  <h1>ASTRA Analyst Recovery Report</h1>
  <div class="meta">Capture: <strong>{{ title }}</strong> | Sample Rate: {{ sample_rate_khz }} kHz | Samples: {{ sample_count }} | Generated: {{ generated_utc }}</div>

  <h2>1. Chosen Parameters &amp; Verdict</h2>
  <div class="grid">
    <div class="card"><div class="k">Modulation</div><div class="v">{{ modulation }} ({{ mod_conf_pct }}%)</div></div>
    <div class="card"><div class="k">Symbol Rate</div><div class="v">{{ symbol_rate_hz }} Bd</div></div>
    <div class="card"><div class="k">Carrier CFO</div><div class="v">{{ cfo_hz }} Hz</div></div>
    <div class="card"><div class="k">SNR / Status</div><div class="v">{{ snr_db }} dB | {{ status }}</div></div>
    <div class="card"><div class="k">CRC-16 Validation</div><div class="v {{ 'pass' if crc_passed else 'fail' }}">{{ crc_status_label }}</div></div>
    <div class="card"><div class="k">Overall Confidence</div><div class="v">{{ overall_conf_pct }}%</div></div>
  </div>

  <h2>2. Signal Evidence (Spectrum &amp; Constellation)</h2>
  <div class="plots">
    <div>
      <img src="data:image/png;base64,{{ spectrum_b64 }}" alt="Power Spectral Density"/>
      <div class="caption"><b>How to read the spectrum:</b> power (dB) is shown against frequency offset
      around the tuned centre. The flat baseline is the noise floor; a raised hump is a real
      carrier/transmission and its width is the occupied bandwidth. The red dashed line marks the estimated
      carrier frequency offset (CFO). A taller peak above the noise floor means a cleaner SNR.</div>
    </div>
    <div>
      <img src="data:image/png;base64,{{ constellation_b64 }}" alt="Baseband Constellation"/>
      <div class="caption"><b>How to read the constellation:</b> each dot is one demodulated symbol drawn at
      its in-phase (I) and quadrature (Q) value. Tight clusters at the expected symbol points mean clean
      demodulation; smeared clusters mean noise/interference; a rotated ring indicates CFO/phase error.
      QPSK should show four clusters, 8PSK eight, 16-QAM a 4x4 grid. EVM measures how far dots sit from
      the ideal points.</div>
    </div>
  </div>

  <h2>3. Candidate Beam &amp; Why Other Candidates Were Rejected</h2>
  <table>
    <thead><tr><th>Rank</th><th>Pipeline / Candidate</th><th>Modulation</th><th>Symbol Rate (Hz)</th><th>Score</th><th>Decision &amp; Rejection Reason</th></tr></thead>
    <tbody>
      {% for c in candidates %}
      <tr>
        <td>#{{ c.rank }}</td>
        <td>{{ c.pipeline_id }}</td>
        <td>{{ c.modulation }}</td>
        <td>{{ c.symbol_rate }}</td>
        <td>{{ c.score }}</td>
        <td>{{ c.reason }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>

  <h2>4. Recovered Payload &amp; Detected Frame Structure</h2>
  <div class="card">
    <p><strong>ASCII Preview:</strong> <code>{{ ascii_preview or '(none)' }}</code></p>
    <p><strong>Hex Preview:</strong> <code>{{ hex_preview or '(none)' }}</code></p>
  </div>
  <table>
    <thead><tr><th>Segment Type</th><th>Bit Range</th><th>Length (bits)</th><th>Confidence</th><th>Detail</th></tr></thead>
    <tbody>
      {% for s in structure_rows %}
      <tr>
        <td>{{ s.type }}</td>
        <td>{{ s.range }}</td>
        <td>{{ s.length }}</td>
        <td>{{ s.confidence }}</td>
        <td>{{ s.detail }}</td>
      </tr>
      {% endfor %}
    </tbody>
  </table>
</body>
</html>
""")


def _render_plots(iq_data: np.ndarray, sample_rate: float) -> tuple[bytes, bytes]:
    iq = np.asarray(iq_data, dtype=np.complex64)
    if len(iq) < 64:
        iq = np.pad(iq, (0, 64 - len(iq)))

    # 1. Spectrum PSD
    fig1, ax1 = plt.subplots(figsize=(5.4, 3.2), dpi=140)
    fig1.patch.set_facecolor("#FCFDFF")
    ax1.set_facecolor("#FCFDFF")
    n_fft = min(2048, len(iq))
    win = np.hanning(n_fft)
    spec = np.fft.fftshift(np.fft.fft(iq[:n_fft] * win))
    psd = 20.0 * np.log10(np.abs(spec) + 1e-9)
    freqs = np.fft.fftshift(np.fft.fftfreq(n_fft, d=1.0 / max(sample_rate, 1.0))) / 1e3
    ax1.plot(freqs, psd, color="#1E4E79", linewidth=1.0)
    ax1.set_title("Power Spectral Density", color="#1E293B", fontsize=10)
    ax1.set_xlabel("Frequency (kHz)", color="#475569", fontsize=8)
    ax1.set_ylabel("Magnitude (dB)", color="#475569", fontsize=8)
    ax1.tick_params(colors="#475569", labelsize=8)
    ax1.grid(alpha=0.25, color="#CBD5E1")
    buf1 = io.BytesIO()
    fig1.tight_layout()
    fig1.savefig(buf1, format="png")
    plt.close(fig1)

    # 2. Constellation scatter
    fig2, ax2 = plt.subplots(figsize=(5.4, 3.2), dpi=140)
    fig2.patch.set_facecolor("#FCFDFF")
    ax2.set_facecolor("#FCFDFF")
    pts = iq[:2048]
    pwr = np.sqrt(np.mean(np.abs(pts) ** 2)) + 1e-9
    pts = pts / pwr
    ax2.scatter(np.real(pts), np.imag(pts), s=6, alpha=0.55, color="#2E6F40")
    ax2.axhline(0, color="#CBD5E1", linewidth=0.7)
    ax2.axvline(0, color="#CBD5E1", linewidth=0.7)
    ax2.set_title("Normalized I/Q Constellation", color="#1E293B", fontsize=10)
    ax2.set_xlabel("In-Phase (I)", color="#475569", fontsize=8)
    ax2.set_ylabel("Quadrature (Q)", color="#475569", fontsize=8)
    ax2.tick_params(colors="#475569", labelsize=8)
    ax2.grid(alpha=0.25, color="#CBD5E1")
    buf2 = io.BytesIO()
    fig2.tight_layout()
    fig2.savefig(buf2, format="png")
    plt.close(fig2)

    return buf1.getvalue(), buf2.getvalue()


def _extract_report_context(iq_data: np.ndarray, sample_rate: float, pipeline_result: Dict[str, Any], stem: str) -> Dict[str, Any]:
    final = pipeline_result.get("final") or {}
    stages = pipeline_result.get("stages") or {}
    mod_stage = stages.get("modulation") or {}
    sr_stage = stages.get("symbol_rate") or {}
    sync_stage = stages.get("synchronization") or {}
    val_stage = stages.get("validation") or {}
    scorer_stage = stages.get("pipeline_scorer") or {}
    bt_stage = stages.get("bitstream_transformer") or {}
    pay_stage = stages.get("payload") or {}
    ing_stage = stages.get("ingestion") or {}

    chosen_mod = str(final.get("modulation") or mod_stage.get("predicted", "UNKNOWN"))
    chosen_baud = float(final.get("symbol_rate_hz") or sr_stage.get("estimated_hz", 0.0) or 0.0)
    mod_conf = float(mod_stage.get("confidence", 0.0) or 0.0)
    overall_conf = float(final.get("overall_confidence", 0.0) or 0.0)
    crc_passed = bool(val_stage.get("passed", False))
    crc_status = str(val_stage.get("crc_status") or ("CRC_PASS" if crc_passed else "CRC_FAIL"))
    crc_status_label = {
        "CRC_PASS": "PASS", "CRC_FAIL": "FAIL",
        "FRAME_NOT_FOUND": "FRAME NOT FOUND", "CRC_UNAVAILABLE": "CRC UNAVAILABLE",
    }.get(crc_status, crc_status)

    # Candidate beam + explicit rejection reasons
    raw_cands = scorer_stage.get("candidates") or []
    if not raw_cands:
        for i, mc in enumerate(mod_stage.get("top_k") or [{"class": chosen_mod, "probability": mod_conf}]):
            raw_cands.append({
                "pipeline_id": f"beam_{i + 1}_{mc.get('class', chosen_mod)}",
                "modulation": mc.get("class", chosen_mod),
                "symbol_rate": round(chosen_baud, 2),
                "score": round(float(mc.get("probability", 0.0)), 4),
            })

    best_id = scorer_stage.get("best_pipeline_id") or (raw_cands[0].get("pipeline_id") if raw_cands else "")
    top_score = float(raw_cands[0].get("score", 0.0)) if raw_cands else 0.0
    cand_rows: List[Dict[str, Any]] = []
    for idx, c in enumerate(raw_cands[:6], start=1):
        pid = str(c.get("pipeline_id", f"cand_{idx}"))
        c_mod = str(c.get("modulation", "UNKNOWN"))
        c_sr = float(c.get("symbol_rate", 0.0) or 0.0)
        c_sc = float(c.get("score", 0.0) or 0.0)
        if pid == best_id or (not best_id and idx == 1):
            reason = f"ACCEPTED — Highest ranked beam ({'CRC-16 verified' if crc_passed else 'best likelihood'})."
        else:
            explicit = c.get("rejection_reason") or c.get("reason")
            if explicit:
                reason = "REJECTED — " + str(explicit)
            else:
                reasons = []
                if c_mod != chosen_mod:
                    reasons.append(f"modulation mismatch vs {chosen_mod}")
                if chosen_baud > 0 and abs(c_sr - chosen_baud) / chosen_baud > 0.05:
                    reasons.append(f"baud deviation ({c_sr:.1f} vs {chosen_baud:.1f} Hz)")
                reasons.append(f"lower beam score ({c_sc:.4f} < {top_score:.4f})")
                reason = "REJECTED — " + "; ".join(reasons)
        cand_rows.append({
            "rank": idx,
            "pipeline_id": pid,
            "modulation": c_mod,
            "symbol_rate": f"{c_sr:,.1f}",
            "score": f"{c_sc:.4f}",
            "reason": reason,
        })

    # Bitstream structure rows (Sync, Header, Payload, CRC)
    regions = bt_stage.get("regions") or []
    structure_rows: List[Dict[str, Any]] = []
    for r in regions[:12]:
        s_bit = int(r.get("start", 0))
        e_bit = int(r.get("end", 0))
        structure_rows.append({
            "type": str(r.get("type", "PAYLOAD")),
            "range": f"{s_bit}..{e_bit}",
            "length": max(0, e_bit - s_bit),
            "confidence": f"{float(r.get('confidence', 0.0)):.2f}",
            "detail": f"Detected by BitstreamStructureModel",
        })
    if not structure_rows:
        # Never invent SYNC/HEADER/CRC boundaries when the detector returned no
        # regions.  A report without a detected frame is honest; a fabricated
        # structure is not.
        structure_rows = [{
            "type": "NOT DETECTED",
            "range": "—",
            "length": 0,
            "confidence": "0.00",
            "detail": "No frame regions were detected by the bitstream structure model for this capture.",
        }]

    return {
        "title": pipeline_result.get("source_name") or stem,
        "sample_rate_khz": f"{sample_rate / 1000.0:.2f}",
        "sample_count": f"{len(iq_data):,}",
        "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "modulation": chosen_mod,
        "mod_conf_pct": f"{mod_conf * 100.0:.1f}",
        "symbol_rate_hz": f"{chosen_baud:,.1f}",
        "cfo_hz": f"{float(sync_stage.get('cfo_hz', 0.0) or 0.0):+.1f}",
        "snr_db": f"{float(ing_stage.get('snr_est_db', 0.0) or 0.0):.1f}",
        "status": str(final.get("status", "UNKNOWN")),
        "crc_passed": crc_passed,
        "crc_status": crc_status,
        "crc_status_label": crc_status_label,
        "overall_conf_pct": f"{overall_conf * 100.0:.1f}",
        "candidates": cand_rows,
        "ascii_preview": str(pay_stage.get("ascii_preview", "")),
        "hex_preview": str(pay_stage.get("hex_preview", "")),
        "structure_rows": structure_rows,
    }


def export_analyst_report(
    iq_data: np.ndarray,
    sample_rate: float,
    pipeline_result: Dict[str, Any],
    out_dir: str | Path,
    stem: str,
    formats: Sequence[str] = ("html", "pdf"),
) -> Dict[str, str]:
    """Exports HTML and/or PDF analyst explainability report for one capture."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    safe_stem = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in stem).strip("._") or "report"

    ctx = _extract_report_context(iq_data, sample_rate, pipeline_result, safe_stem)
    spec_png, const_png = _render_plots(iq_data, sample_rate)

    exported: Dict[str, str] = {}
    fmt_set = {f.lower() for f in formats}

    if "html" in fmt_set:
        html_file = out_path / f"{safe_stem}_report.html"
        html_str = _HTML_TEMPLATE.render(
            **ctx,
            spectrum_b64=base64.b64encode(spec_png).decode("ascii"),
            constellation_b64=base64.b64encode(const_png).decode("ascii"),
        )
        html_file.write_text(html_str, encoding="utf-8")
        exported["html"] = str(html_file)

    if "pdf" in fmt_set:
        pdf_file = out_path / f"{safe_stem}_report.pdf"
        doc = SimpleDocTemplate(str(pdf_file), pagesize=A4, leftMargin=1.5 * cm, rightMargin=1.5 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm)
        styles = getSampleStyleSheet()
        h1 = ParagraphStyle("ASTRAH1", parent=styles["Heading1"], textColor=colors.HexColor("#005f99"), fontSize=16, spaceAfter=6)
        h2 = ParagraphStyle("ASTRAH2", parent=styles["Heading2"], textColor=colors.HexColor("#0b3d60"), fontSize=12, spaceBefore=10, spaceAfter=4)
        body = styles["BodyText"]
        small = ParagraphStyle("ASTRASmall", parent=styles["BodyText"], fontSize=8.5, leading=11)
        caption = ParagraphStyle("ASTRACaption", parent=styles["BodyText"], fontSize=8, leading=10.5,
                                 textColor=colors.HexColor("#475569"), spaceBefore=2, spaceAfter=4)

        story: List[Any] = [
            Paragraph(f"ASTRA Analyst Report — {ctx['title']}", h1),
            Paragraph(f"Sample Rate: {ctx['sample_rate_khz']} kHz | Samples: {ctx['sample_count']} | Generated: {ctx['generated_utc']}", small),
            Spacer(1, 8),
            Paragraph("1. Chosen Parameters & Verdict", h2),
        ]

        param_table = Table([
            ["Modulation", f"{ctx['modulation']} ({ctx['mod_conf_pct']}%)", "Symbol Rate", f"{ctx['symbol_rate_hz']} Bd"],
            ["Carrier CFO", f"{ctx['cfo_hz']} Hz", "SNR / Status", f"{ctx['snr_db']} dB | {ctx['status']}"],
            ["CRC-16 Validation", ctx["crc_status_label"], "Overall Confidence", f"{ctx['overall_conf_pct']}%"],
        ], colWidths=[3.5 * cm, 5.2 * cm, 3.5 * cm, 5.2 * cm])
        param_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#e8f1f8")),
            ("BACKGROUND", (2, 0), (2, -1), colors.HexColor("#e8f1f8")),
            ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ]))
        story.extend([param_table, Spacer(1, 8), Paragraph("2. Signal Evidence (Spectrum & Constellation)", h2)])

        plot_tbl = Table([[
            RLImage(io.BytesIO(spec_png), width=8.6 * cm, height=5.1 * cm),
            RLImage(io.BytesIO(const_png), width=8.6 * cm, height=5.1 * cm),
        ]])
        story.extend([plot_tbl,
                      Paragraph("<b>How to read the spectrum:</b> power (dB) vs frequency offset around the tuned "
                                "centre. The flat baseline is the noise floor; a raised hump is a real transmission "
                                "and its width is occupied bandwidth. The red dashed line marks estimated CFO.", caption),
                      Paragraph("<b>How to read the constellation:</b> each dot is one demodulated symbol (I vs Q). "
                                "Tight clusters at expected points mean clean demodulation; spread means noise/EVM; "
                                "a rotated ring indicates CFO/phase error. QPSK = 4 clusters, 8PSK = 8, 16-QAM = 4x4.", caption),
                      Spacer(1, 8), Paragraph("3. Candidate Comparison & Rejection Reasons", h2)])

        cand_data = [["Rank", "Candidate", "Mod", "Baud", "Score", "Decision / Rejection Reason"]]
        for c in ctx["candidates"]:
            cand_data.append([
                f"#{c['rank']}",
                Paragraph(c["pipeline_id"], small),
                c["modulation"],
                c["symbol_rate"],
                c["score"],
                Paragraph(c["reason"], small),
            ])
        cand_tbl = Table(cand_data, colWidths=[1.0 * cm, 3.6 * cm, 1.8 * cm, 2.0 * cm, 1.6 * cm, 7.4 * cm])
        cand_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b3d60")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        story.extend([cand_tbl, Spacer(1, 8), Paragraph("4. Recovered Payload & Frame Structure", h2)])
        story.append(Paragraph(f"<b>ASCII:</b> {ctx['ascii_preview'] or '(none)'}", body))
        story.append(Paragraph(f"<b>Hex:</b> {ctx['hex_preview'] or '(none)'}", small))
        story.append(Spacer(1, 4))

        st_data = [["Segment", "Bit Range", "Length", "Conf", "Detail"]]
        for s in ctx["structure_rows"]:
            st_data.append([s["type"], s["range"], str(s["length"]), s["confidence"], Paragraph(s["detail"], small)])
        st_tbl = Table(st_data, colWidths=[2.4 * cm, 2.4 * cm, 1.8 * cm, 1.6 * cm, 9.2 * cm])
        st_tbl.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0b3d60")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
        ]))
        story.append(st_tbl)
        doc.build(story)
        exported["pdf"] = str(pdf_file)

    return exported
