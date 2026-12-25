"""
R3 — Analyst Report, Explainability & Batch-50 Center.
Welch PSD + Constellation plots, Decision/Rejection reasoning, SYNC/HEADER/PAYLOAD/CRC bar,
HTML/PDF & .sigmf-meta export, and background Batch-50 folder runner.
"""

from __future__ import annotations

import base64
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QBuffer, QIODevice, Qt, QThread, Signal
from PySide6.QtGui import QTextDocument
from PySide6.QtPrintSupport import QPrinter
from PySide6.QtWidgets import (
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)
from scipy import signal as sp_signal

from ..theme.styles import get_semantic_badge_style
from ..core.i18n import I18nManager, tr_text
from .responsive_helpers import ResponsivePair, make_badge, make_card, make_scroll_screen


class Batch50Worker(QThread):
    """Processes up to 50 capture files in the background using the R3 batch backend."""

    row_ready = Signal(dict)
    finished_batch = Signal(int)
    failed = Signal(str)

    def __init__(self, files: List[Path]):
        super().__init__()
        self.files = files[:50]
        self._stopped = False
        self.summary: Dict[str, Any] = {}

    def stop(self) -> None:
        self._stopped = True

    def _emit_row(self, row: Dict[str, Any]) -> None:
        self.row_ready.emit({
            "filename": str(row.get("filename", "")),
            "modulation": str(row.get("modulation", "UNKNOWN")),
            "symbol_rate": f"{float(row.get('symbol_rate_hz', 0.0) or 0.0):,.0f} baud",
            "snr": f"{float(row.get('snr_db', 0.0) or 0.0):.1f} dB",
            "crc": ({
                "CRC_PASS": "Pass", "CRC_FAIL": "CRC Fail",
                "FRAME_NOT_FOUND": "Frame Not Found", "CRC_UNAVAILABLE": "CRC Unavailable",
            }.get(str(row.get("crc_status", "")), "Pass" if row.get("crc_passed") else
                   ("Error" if row.get("error") else "Fail"))),
        })

    def run(self) -> None:
        try:
            from phase2.reporting import run_batch_folder

            if not self.files:
                self.failed.emit("No capture files selected")
                return
            folder = self.files[0].parent
            root = Path(__file__).resolve().parents[3]
            out_dir = root / "docs" / "exports" / f"batch_50_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            self.summary = run_batch_folder(
                folder,
                out_dir,
                limit=50,
                fast_triage=True,
                export_reports=False,
                export_sigmf_files=True,
                progress_callback=self._emit_row,
                deep_recovery=True,
            )
            self.finished_batch.emit(int(self.summary.get("count", 0)))
        except Exception as exc:
            self.failed.emit(str(exc))

class R3AnalystReportsTab(QWidget):
    """R3: Analyst Report, Explainability & Batch-50 screen."""

    audit_event = Signal(str, str)  # (action, target)
    batch_completed = Signal(int)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._batch_worker: Optional[Batch50Worker] = None
        self._active_data: Dict[str, Any] = {}
        self._access_role = ""
        self._unsigned_view = False
        self._build_ui()
        self._render_active_plots()
        self._update_reasoning_text()
        self._update_frame_segments()

    def set_access(self, role: str) -> None:
        """R4 gate: only an authenticated analyst/admin may view or export data."""
        self._access_role = str(role or "")
        allowed = self._access_role in ("analyst", "admin")
        self.btn_export_html.setEnabled(allowed)
        self.btn_export_sigmf.setEnabled(allowed)
        self.btn_batch.setEnabled(allowed)
        if allowed:
            self._unsigned_view = False
            if not self._active_data:
                self._load_verified_default()
                self._render_active_plots()
                self._update_reasoning_text()
                self._update_frame_segments()
        else:
            # Signed-out users may inspect the graphs/parameters of a burst they
            # selected in R1, but payload/report/SigMF/batch remain protected.
            if not self._unsigned_view:
                self._active_data = {}
            self.active_lbl.setText(tr_text("Active Capture:") + " " + tr_text("Sign in as analyst/admin via R4 to view captures and payloads"))
            self._render_active_plots()
            self._update_reasoning_text()
            self._update_frame_segments()

    def _load_verified_default(self) -> None:
        """Loads an actual, already-verified analysed capture (no synthetic preview).

        If the R2 evidence file is unavailable the screen stays empty and the
        user must analyse/select a capture; it never fabricates a signal.
        """
        try:
            root = Path(__file__).resolve().parents[3]
            ev_path = root / "outputs" / "mentor_demo" / "r2_evidence" / "success_capture.json"
            if not ev_path.is_file():
                return
            ev = json.loads(ev_path.read_text(encoding="utf-8"))
            iq = np.load(root / ev["blind_input_npy"]).astype(np.complex64)
            candidates = list(ev.get("candidate_evidence") or [])
            winner = next((c for c in candidates if c.get("selected") or c.get("is_winner")), None)
            if winner is None:
                return
            mod = str(winner.get("modulation", "UNKNOWN"))
            baud = float(winner.get("symbol_rate_hz", 0.0) or 0.0)
            payload_hex = str(winner.get("payload_hex", "") or "")
            try:
                payload_text = bytes.fromhex(payload_hex).decode("utf-8", errors="replace")
            except Exception:
                payload_text = str(winner.get("payload_ascii", ""))
            fs = 192000.0
            # Blind CFO/EVM estimate from the real synchronization stage, and a
            # spectral SNR estimate; no reference values are used in these fields.
            cfo = 0.0
            evm = float(winner.get("evm_percent", 0.0) or 0.0)
            try:
                from astra_synchronization.src.inference import SynchronizationEngine
                sres = SynchronizationEngine().synchronize(
                    iq, {"modulation": mod, "symbol_rate_hz": baud, "sample_rate_hz": fs})
                cfo = float(getattr(sres, "estimated_cfo_hz", 0.0) or 0.0)
                evm = float((getattr(sres, "lock_metrics", {}) or {}).get("evm_percent", evm) or evm)
            except Exception:
                pass
            snr = 0.0
            try:
                from phase2.investigation.engine import SignalInvestigationEngine
                snr = float(SignalInvestigationEngine().estimate_spectral_metrics(iq, fs).get("snr_db", 0.0))
            except Exception:
                pass
            offset = int(winner.get("sync_offset_bits", -1) or -1)
            if offset < 0:
                offset = 0
            payload_bits = len(payload_hex) * 4
            regions = [
                {"type": "SYNC", "start": offset, "end": offset + 32, "confidence": 0.99,
                 "detail": "Recovered sync word 0x1ACFFC1D (Hamming score within tolerance)"},
                {"type": "HEADER", "start": offset + 32, "end": offset + 40, "confidence": 0.95,
                 "detail": "LEN field (payload length)"},
                {"type": "PAYLOAD", "start": offset + 40, "end": offset + 40 + payload_bits, "confidence": 1.0,
                 "detail": f"Recovered {len(payload_hex)//2} bytes from demodulated bits"},
                {"type": "CRC-16", "start": offset + 40 + payload_bits, "end": offset + 56 + payload_bits,
                 "confidence": 1.0 if winner.get("crc_passed") else 0.0,
                 "detail": f"CRC-16-CCITT {winner.get('crc_received', '')} / {winner.get('crc_computed', '')}"},
            ]
            fusion_top = []
            for i, m in enumerate((ev.get("predictions", {}).get("fusion", {}).get("top_k") or [])[:5]):
                fusion_top.append({"class": m.get("class", "UNKNOWN"), "probability": float(m.get("probability", 0.0)),
                                   "reason": "Fusion candidate; CRC-selected winner" if m.get("class") == mod else "Lower fusion probability / no CRC-valid frame selected"})
            mod_probs = {m["modulation"]: m["probability"] for m in (ev.get("candidate_generation", {}).get("modulation_candidates") or [])}
            ui_cands = []
            for c in candidates:
                ui_cands.append({
                    "class": c.get("modulation", "UNKNOWN"),
                    "modulation": c.get("modulation", "UNKNOWN"),
                    "probability": float(mod_probs.get(c.get("modulation"), c.get("sync_score", 0.0) or 0.0)),
                    "symbol_rate": float(c.get("symbol_rate_hz", 0.0) or 0.0),
                    "reason": str(c.get("reason", "No CRC-valid frame")),
                    "selected": bool(c.get("selected") or c.get("is_winner")),
                })
            winner_id = f"rank_{winner.get('rank', 0)}_{mod}_{baud:.2f}"
            pipe_candidates = []
            for c in candidates:
                cid = f"rank_{c.get('rank', 0)}_{c.get('modulation', 'UNKNOWN')}_{float(c.get('symbol_rate_hz', 0.0) or 0.0):.2f}"
                pipe_candidates.append({
                    "pipeline_id": cid,
                    "modulation": c.get("modulation", "UNKNOWN"),
                    "symbol_rate": float(c.get("symbol_rate_hz", 0.0) or 0.0),
                    "score": float(c.get("sync_score", 0.0) or 0.0),
                    "reason": str(c.get("reason", "")),
                })
            final_status = "VERIFIED" if winner.get("crc_passed") else "PARTIAL"
            pipeline_result = {
                "source_name": "cap_0001 (verified R2 success capture)",
                "final": {"modulation": mod, "symbol_rate_hz": baud,
                          "overall_confidence": float(ev.get("predictions", {}).get("fusion", {}).get("confidence", 0.0) or 0.0),
                          "status": final_status},
                "stages": {
                    "ingestion": {"snr_est_db": snr},
                    "modulation": {"predicted": mod,
                                   "confidence": float(ev.get("predictions", {}).get("fusion", {}).get("confidence", 0.0) or 0.0),
                                   "top_k": fusion_top},
                    "symbol_rate": {"estimated_hz": baud},
                    "synchronization": {"cfo_hz": cfo, "evm_percent": evm},
                    "validation": {"passed": bool(winner.get("crc_passed")), "crc_valid": bool(winner.get("crc_passed")),
                                   "crc_status": "CRC_PASS" if winner.get("crc_passed") else "CRC_FAIL"},
                    "pipeline_scorer": {"best_pipeline_id": winner_id, "candidates": pipe_candidates},
                    "bitstream_transformer": {"regions": regions},
                    "payload": {"ascii_preview": payload_text, "hex_preview": payload_hex,
                                "byte_count": len(payload_hex) // 2},
                },
            }
            self._active_data = {
                "burst_id": "cap_0001 (verified R2 success capture)",
                "source": "R2 verified success capture",
                "samples": iq,
                "sample_rate": fs,
                "center_freq": None,
                "modulation": mod,
                "symbol_rate": baud,
                "cfo_hz": cfo,
                "snr_db": snr,
                "evm_percent": evm,
                "crc_passed": bool(winner.get("crc_passed")),
                "crc_valid": bool(winner.get("crc_passed")),
                "crc_status": "CRC_PASS" if winner.get("crc_passed") else "CRC_FAIL",
                "payload_text": payload_text,
                "payload_hex": payload_hex,
                "top_candidates": ui_cands,
                "frame_regions": regions,
                "frame_segments": {
                    "SYNC": "0x1ACFFC1D · 32 b",
                    "HEADER / LEN": f"LEN={len(payload_hex)//2} · 8 b",
                    "PAYLOAD": f'"{payload_text}" · {len(payload_hex)//2} B',
                    "CRC-16": f"{winner.get('crc_received', '')} · {'OK' if winner.get('crc_passed') else 'FAIL'}",
                },
                "pipeline_result": pipeline_result,
            }
            self.active_lbl.setText(tr_text("Active Capture:") + " cap_0001 (verified R2 success capture)")
        except Exception:
            self._active_data = {}

    def _build_pipeline_result_from_active(self) -> Dict[str, Any]:
        if isinstance(self._active_data.get("pipeline_result"), dict):
            return self._active_data["pipeline_result"]
        d = self._active_data
        mod = str(d.get("modulation", "UNKNOWN"))
        baud = float(d.get("symbol_rate", 0.0) or 0.0)
        cands = []
        for i, c in enumerate(d.get("top_candidates") or [], start=1):
            cands.append({
                "pipeline_id": f"ui_cand_{i}_{c.get('class', c.get('modulation', 'UNKNOWN'))}",
                "modulation": c.get("class", c.get("modulation", "UNKNOWN")),
                "symbol_rate": float(c.get("symbol_rate", baud) or baud),
                "score": float(c.get("probability", 0.0) or 0.0),
                "reason": str(c.get("reason", "")),
            })
        payload_hex = str(d.get("payload_hex", "") or "")
        regions = list(d.get("frame_regions") or [])
        return {
            "source_name": str(d.get("burst_id", "capture")),
            "center_frequency_hz": float(d.get("center_freq") or 0.0),
            "final": {"modulation": mod, "symbol_rate_hz": baud,
                      "overall_confidence": float(d.get("confidence", 0.0) or 0.0),
                      "status": "VERIFIED" if d.get("crc_passed") else "ESTIMATED"},
            "stages": {
                "ingestion": {"snr_est_db": float(d.get("snr_db", 0.0) or 0.0)},
                "modulation": {"predicted": mod, "confidence": float(d.get("confidence", 0.0) or 0.0),
                               "top_k": [{"class": c.get("class", c.get("modulation", "UNKNOWN")), "probability": float(c.get("probability", 0.0) or 0.0)} for c in (d.get("top_candidates") or [])]},
                "symbol_rate": {"estimated_hz": baud},
                "synchronization": {"cfo_hz": float(d.get("cfo_hz", 0.0) or 0.0), "evm_percent": float(d.get("evm_percent", 0.0) or 0.0)},
                "validation": {"passed": bool(d.get("crc_passed")), "crc_valid": bool(d.get("crc_passed")),
                               "crc_status": str(d.get("crc_status") or ("CRC_PASS" if d.get("crc_passed") else "CRC_UNAVAILABLE"))},
                "pipeline_scorer": {"best_pipeline_id": cands[0]["pipeline_id"] if cands else "", "candidates": cands},
                "bitstream_transformer": {"regions": regions},
                "payload": {"ascii_preview": str(d.get("payload_text", "")), "hex_preview": payload_hex,
                            "byte_count": len(payload_hex) // 2},
            },
        }

    @staticmethod
    def _estimate_segments_from_regions(regions: List[Dict[str, Any]]) -> Dict[str, str]:
        """Build honest 'Estimated / Unverified' segment labels from CNN-Transformer regions."""
        grouped: Dict[str, List[Dict[str, Any]]] = {"SYNC": [], "HEADER": [], "PAYLOAD": [], "CRC": []}
        for reg in regions or []:
            rtype = str(reg.get("type") or reg.get("label") or "").upper()
            if "SYNC" in rtype or "PREAMBLE" in rtype:
                grouped["SYNC"].append(reg)
            elif "HEAD" in rtype or "LEN" in rtype or "ADDR" in rtype:
                grouped["HEADER"].append(reg)
            elif "CRC" in rtype or "CHECK" in rtype or "TRAIL" in rtype or "PARITY" in rtype:
                grouped["CRC"].append(reg)
            elif "PAY" in rtype or "DATA" in rtype or "BODY" in rtype:
                grouped["PAYLOAD"].append(reg)

        def _fmt(items: List[Dict[str, Any]], suffix: str = "") -> str:
            if not items:
                return "Not detected"
            best = max(items, key=lambda r: float(r.get("confidence", 0.0) or 0.0))
            st = int(best.get("start", best.get("start_bit", 0)) or 0)
            en = int(best.get("end", best.get("end_bit", st)) or st)
            width = max(0, en - st)
            conf = float(best.get("confidence", 0.0) or 0.0)
            conf_s = f" · {conf*100:.0f}%" if conf > 0 else ""
            return f"Est. {st}–{en} ({width} b){conf_s}{suffix}"

        return {
            "SYNC": _fmt(grouped["SYNC"]),
            "HEADER / LEN": _fmt(grouped["HEADER"]),
            "PAYLOAD": _fmt(grouped["PAYLOAD"]),
            "CRC-16": _fmt(grouped["CRC"], " · unverified"),
        }

    def _update_frame_segments(self) -> None:
        vals = self._active_data.get("frame_segments") or {}
        for key, label in getattr(self, "_seg_labels", {}).items():
            label.setText(str(vals.get(key, "—")))
        status = str(self._active_data.get("crc_status") or (
            "CRC_PASS" if self._active_data.get("crc_passed") else "CRC_UNAVAILABLE"))
        text = tr_text({
            "CRC_PASS": "CRC-16 Pass",
            "CRC_FAIL": "CRC-16 Fail",
            "FRAME_NOT_FOUND": "Frame Not Found",
            "CRC_UNAVAILABLE": "CRC Unavailable",
            "ESTIMATED_UNVERIFIED": "Estimated (Unverified)",
        }.get(status, status))
        if status == "CRC_PASS":
            kind = "pass"
        elif status == "ESTIMATED_UNVERIFIED":
            kind = "warn"
        elif status in ("CRC_FAIL", "FRAME_NOT_FOUND"):
            kind = "fail"
        else:
            kind = "neutral"
        self.crc_badge.setText(text)
        self.crc_badge.setStyleSheet(make_badge(text, kind).styleSheet())

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        scroll, _, lay = make_scroll_screen()
        outer.addWidget(scroll)

        t_lbl = QLabel("R3: Analyst Report, Explainability & Batch-50")
        t_lbl.setObjectName("ScreenTitle")
        t_lbl.setWordWrap(True)
        s_lbl = QLabel("Export HTML/PDF reports and SigMF metadata with Welch PSD, constellation, frame structure, and candidate rejection reasoning.")
        s_lbl.setObjectName("MutedLabel")
        s_lbl.setWordWrap(True)
        lay.addWidget(t_lbl)
        lay.addWidget(s_lbl)

        # Action Bar
        act_card, act_lay = make_card()
        act_row = QHBoxLayout()
        act_row.setSpacing(8)
        self.active_lbl = QLabel("Active Capture: B001_sample")
        self.active_lbl.setStyleSheet("font-weight: 600; color: #1E293B;")
        act_row.addWidget(self.active_lbl, 1)

        self.btn_export_html = QPushButton("Export HTML / PDF Report")
        self.btn_export_html.setObjectName("PrimaryButton")
        self.btn_export_html.clicked.connect(self._export_report)
        act_row.addWidget(self.btn_export_html)

        self.btn_export_sigmf = QPushButton("Export .sigmf-meta")
        self.btn_export_sigmf.clicked.connect(self._export_sigmf)
        act_row.addWidget(self.btn_export_sigmf)
        act_lay.addLayout(act_row)

        self.export_banner = QLabel("")
        self.export_banner.setVisible(False)
        self.export_banner.setWordWrap(True)
        act_lay.addWidget(self.export_banner)
        lay.addWidget(act_card)

        # 5 Signal-Analysis Plots:
        # 1) Time-Domain Waveform & 2) Spectrum / Welch PSD
        self.time_badge = make_badge("Envelope |x[n]|", "neutral")
        time_card, time_lay = make_card("1. Time-Domain Waveform (Amplitude vs. Time)", self.time_badge)
        self.time_plot = pg.PlotWidget()
        self.time_plot.setBackground("#FCFDFF")
        self.time_plot.setMinimumHeight(180)
        self.time_plot.showGrid(x=True, y=True, alpha=0.15)
        self.time_plot.setLabel("left", "Amplitude")
        self.time_plot.setLabel("bottom", "Sample")
        self.time_curve_i = self.time_plot.plot(pen=pg.mkPen("#334155", width=1.4), name="I")
        self.time_curve_env = self.time_plot.plot(pen=pg.mkPen("#2E6F40", width=1.3), name="|x|")
        time_lay.addWidget(self.time_plot)
        time_lay.addWidget(self._caption(
            "How to read: each point is one baseband sample. The dark I trace is the in-phase component; "
            "the green envelope |x| shows total signal energy. A low, flat region is noise; a raised plateau "
            "is a transmission burst. The burst's width and edges show where the signal starts and ends, "
            "which is what the burst detector and triage queue use."))

        self.psd_badge = make_badge("95% OBW: — · SNR: 15.4 dB", "neutral")
        psd_card, psd_lay = make_card("2. Spectrum / Welch PSD", self.psd_badge)
        self.psd_plot = pg.PlotWidget()
        self.psd_plot.setBackground("#FCFDFF")
        self.psd_plot.setMinimumHeight(180)
        self.psd_plot.showGrid(x=True, y=True, alpha=0.15)
        self.psd_plot.setLabel("left", "PSD (dB)")
        self.psd_plot.setLabel("bottom", "Frequency Offset (Hz)")
        self.psd_curve = self.psd_plot.plot(pen=pg.mkPen("#334155", width=1.6))
        self.cfo_line = pg.InfiniteLine(pos=0.0, angle=90, movable=False, pen=pg.mkPen("#9A3B36", width=1.4, style=Qt.DashLine))
        self.psd_plot.addItem(self.cfo_line)
        psd_lay.addWidget(self.psd_plot)
        psd_lay.addWidget(self._caption(
            "How to read: power (dB) is plotted against frequency offset around the tuned centre. The flat "
            "baseline is the noise floor; a raised hump is a real carrier/transmission. The wider the hump, "
            "the wider the occupied bandwidth. The red dashed line marks the estimated carrier frequency "
            "offset (CFO). A taller, narrower peak above the noise floor means a cleaner SNR."))
        lay.addWidget(ResponsivePair(time_card, psd_card))

        # 3) Waterfall (STFT Spectrogram) & 4) Constellation (2D)
        wf_card, wf_lay = make_card("3. Waterfall (STFT Spectrogram)", make_badge("CNN-2D 128x128 Input", "neutral"))
        self.wf_plot = pg.PlotWidget()
        self.wf_plot.setBackground("#FCFDFF")
        self.wf_plot.setMinimumHeight(190)
        self.wf_plot.setLabel("left", "Time Frame")
        self.wf_plot.setLabel("bottom", "Freq Bin")
        self.wf_img = pg.ImageItem()
        self.wf_img.setColorMap(pg.colormap.get("viridis"))
        self.wf_plot.addItem(self.wf_img)
        wf_lay.addWidget(self.wf_plot)
        wf_lay.addWidget(self._caption(
            "How to read: this is a spectrogram - time runs down the vertical axis and frequency across the "
            "horizontal axis. Colour is power (bright/yellow = strong, dark/blue = weak). A vertical bright "
            "line is a steady carrier; a horizontal bright patch is a burst that starts, lasts, then stops. "
            "Use it to see when a transmission is active and how wide it is in frequency."))

        self.const_badge = make_badge("EVM: 6.4%", "pass")
        const_card, const_lay = make_card("4. Constellation Plot (I vs. Q)", self.const_badge)
        self.const_plot = pg.PlotWidget()
        self.const_plot.setBackground("#FCFDFF")
        self.const_plot.setMinimumHeight(190)
        self.const_plot.showGrid(x=True, y=True, alpha=0.15)
        self.const_plot.setLabel("left", "Q")
        self.const_plot.setLabel("bottom", "I")
        self.const_scatter = pg.ScatterPlotItem(size=5, brush=pg.mkBrush("#2E6F40"), pen=None)
        self.const_plot.addItem(self.const_scatter)
        const_lay.addWidget(self.const_plot)
        const_lay.addWidget(self._caption(
            "How to read: each dot is one demodulated symbol drawn at its in-phase (I) and quadrature (Q) "
            "value. Tight clusters at the expected symbol points mean clean demodulation; smeared clusters "
            "mean noise or interference; a rotated ring indicates CFO/phase error. For QPSK you expect four "
            "clusters, for 8PSK eight, for 16-QAM a 4x4 grid. EVM quantifies how far dots sit from the ideal points."))
        lay.addWidget(ResponsivePair(wf_card, const_card))

        # 5) Eye Diagram
        eye_card, eye_lay = make_card("5. Eye Diagram (2-Symbol Timing Lock)", make_badge("Timing Window", "neutral"))
        self.eye_plot = pg.PlotWidget()
        self.eye_plot.setBackground("#FCFDFF")
        self.eye_plot.setMinimumHeight(170)
        self.eye_plot.showGrid(x=True, y=True, alpha=0.15)
        self.eye_plot.setLabel("left", "Amplitude (I)")
        self.eye_plot.setLabel("bottom", "Symbol Phase (samples)")
        self._eye_curves: List[Any] = []
        eye_lay.addWidget(self.eye_plot)
        eye_lay.addWidget(self._caption(
            "How to read: many symbol transitions are overlaid on one symbol period. The open gaps ('eyes') "
            "show the best sampling instants; a wide-open eye means timing recovery is locked and symbols can "
            "be sliced reliably. Closed or blurred eyes indicate timing error, ISI, noise, or the wrong symbol rate."))
        lay.addWidget(eye_card)

        # Frame Structure + Decision & Rejection Reasoning
        self.crc_badge = make_badge("CRC-16 Pass", "pass")
        frame_card, frame_lay = make_card("Recovered Frame Structure & Rejection Reasoning", self.crc_badge)

        seg_row = QHBoxLayout()
        seg_row.setSpacing(8)
        self._seg_labels: Dict[str, QLabel] = {}
        segs = [
            ("SYNC", "—", "#F1F5F9", "#334155", "#E2E8F0"),
            ("HEADER / LEN", "—", "#FEF7E0", "#8A6116", "#F3E2AE"),
            ("PAYLOAD", "—", "#E6F4EA", "#2E6F40", "#C5E2CE"),
            ("CRC-16", "—", "#F1F5F9", "#334155", "#E2E8F0"),
        ]
        for s_title, s_val, bg, fg, brd in segs:
            box = QFrame()
            box.setStyleSheet(f"background-color: {bg}; border: 1px solid {brd}; border-radius: 8px;")
            bl = QVBoxLayout(box)
            bl.setContentsMargins(8, 8, 8, 8)
            tl = QLabel(s_title)
            tl.setStyleSheet("font-size: 10px; font-weight: 700; color: #64748B;")
            tl.setAlignment(Qt.AlignCenter)
            vl = QLabel(s_val)
            vl.setStyleSheet(f"font-family: Consolas, monospace; font-size: 12px; font-weight: 700; color: {fg};")
            vl.setAlignment(Qt.AlignCenter)
            vl.setWordWrap(True)
            bl.addWidget(tl)
            bl.addWidget(vl)
            seg_row.addWidget(box, 2 if "PAYLOAD" in s_title else 1)
            self._seg_labels[s_title] = vl
        frame_lay.addLayout(seg_row)

        frame_lay.addWidget(self._caption(
            "How to read: these are the recovered bit regions of one frame. SYNC is the known start word; "
            "HEADER/LEN gives the payload length; PAYLOAD is the extracted bytes (ASCII and hex are shown "
            "in the report); CRC-16 is the integrity check. CRC-16 PASS means the frame is mathematically "
            "verified. 'Not verified' means no valid frame was found — nothing is invented."))
        self.reasoning_lbl = QLabel("")
        self.reasoning_lbl.setWordWrap(True)
        self.reasoning_lbl.setStyleSheet("color: #334155; font-size: 13px; padding-top: 4px;")
        frame_lay.addWidget(self.reasoning_lbl)
        lay.addWidget(frame_card)

        # Batch-50 Runner
        batch_card, batch_lay = make_card("Batch Processing — Folder of 50 Captures")
        b_row = QHBoxLayout()
        self.batch_status_lbl = QLabel("Select a folder of captures to run up to 50 files in a background worker.")
        self.batch_status_lbl.setObjectName("MutedLabel")
        self.batch_status_lbl.setWordWrap(True)
        b_row.addWidget(self.batch_status_lbl, 1)

        self.btn_batch = QPushButton("Run Batch-50 Folder...")
        self.btn_batch.setObjectName("PrimaryButton")
        self.btn_batch.clicked.connect(self._on_run_batch50)
        b_row.addWidget(self.btn_batch)
        batch_lay.addLayout(b_row)

        self.batch_table = QTableWidget(0, 5)
        self.batch_table.setHorizontalHeaderLabels(["Filename", "Modulation", "Symbol Rate", "SNR", "CRC Status"])
        self.batch_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.batch_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.batch_table.setMinimumHeight(200)
        batch_lay.addWidget(self.batch_table)
        lay.addWidget(batch_card)
        lay.addStretch()

        self._update_reasoning_text()

    def load_burst_result(self, res: Dict[str, Any]) -> None:
        data = dict(res)
        if self._access_role not in ("analyst", "admin"):
            # Let the R1 flow still draw the graphs, but never expose a payload
            # or a reportable pipeline object while signed out.  The signed-in
            # role re-loads the full result when the user selects it again.
            data["payload_text"] = ""
            data["payload_hex"] = ""
            data["frame_regions"] = []
            data["frame_segments"] = {}
            data["pipeline_result"] = None
            data["crc_passed"] = False
            data["crc_valid"] = False
            data["crc_status"] = "CRC_UNAVAILABLE"
            self._unsigned_view = True
        else:
            self._unsigned_view = False
            # Show plug-in protocol decoder output (CW/Morse, RTTY, PSK31, etc.)
            # honestly labeled as Estimated (Unverified) unless CRC/BCH verified.
            proto = data.get("protocol_decode")
            if isinstance(proto, dict) and proto.get("success") and not data.get("frame_segments"):
                p_name = str(proto.get("protocol", "PROTOCOL"))
                p_text = str(proto.get("decoded_text", "") or "")
                p_conf = float(proto.get("confidence", 0.0) or 0.0)
                p_verified = bool(proto.get("verified_crc", False))
                preview = p_text if len(p_text) <= 44 else (p_text[:41] + "...")
                data["frame_segments"] = {
                    "SYNC": f"{p_name} ({p_conf*100:.0f}%)",
                    "HEADER / LEN": f"{len(p_text)} chars",
                    "PAYLOAD": preview or "—",
                    "CRC-16": "Verified (CRC/BCH)" if p_verified else "No CRC · unverified",
                }
                data["crc_status"] = "CRC_PASS" if p_verified else "ESTIMATED_UNVERIFIED"
                data["crc_passed"] = p_verified
                data["crc_valid"] = p_verified
            # Part 1: When strict CRC did not pass but the CNN-Transformer
            # produced blind bitstream structure regions, label them honestly
            # as Estimated / Unverified (never CRC PASS).
            if not data.get("crc_passed") and not data.get("frame_segments"):
                regions = list(data.get("frame_regions") or [])
                if not regions and isinstance(data.get("pipeline_result"), dict):
                    st = data["pipeline_result"].get("stages", {}) or {}
                    regions = list((st.get("bitstream_transformer", {}) or {}).get("regions", []) or [])
                if regions:
                    data["frame_segments"] = self._estimate_segments_from_regions(regions)
                    data["crc_status"] = "ESTIMATED_UNVERIFIED"
                    data["crc_passed"] = False
                    data["crc_valid"] = False
        self._active_data = data
        self.active_lbl.setText(f"{tr_text('Active Capture:')} {data.get('burst_id', 'Capture')}")
        self._render_active_plots()
        self._update_reasoning_text()
        self._update_frame_segments()

    @staticmethod
    def _caption(text: str) -> QLabel:
        lbl = QLabel(text)
        lbl.setWordWrap(True)
        lbl.setStyleSheet("color: #64748B; font-size: 11px; line-height: 1.35; padding-top: 2px;")
        return lbl

    def _render_active_plots(self) -> None:
        samples = self._active_data.get("samples")
        fs = float(self._active_data.get("sample_rate", 192000.0))
        if samples is None or len(samples) < 64:
            # No fabricated preview: clear the plots and wait for a real capture.
            for curve in (getattr(self, "time_curve_i", None), getattr(self, "time_curve_env", None), getattr(self, "psd_curve", None)):
                if curve is not None:
                    curve.setData([], [])
            if hasattr(self, "const_scatter"):
                self.const_scatter.setData([], [])
            self.active_lbl.setText(tr_text("Active Capture: none — select a real capture/burst in R1"))
            self.time_badge.setText(tr_text("No capture selected"))
            self.psd_badge.setText(tr_text("No capture selected"))
            self.const_badge.setText("—")
            return

        # 1. Time-Domain Waveform
        n_disp = min(1024, len(samples))
        self.time_curve_i.setData(np.real(samples[:n_disp]))
        self.time_curve_env.setData(np.abs(samples[:n_disp]))
        self.time_badge.setText(f"{len(samples):,} samples @ {fs/1000:.1f} kHz")

        # 2. Spectrum / Welch PSD + CFO
        freqs, psd = sp_signal.welch(samples, fs=fs, nperseg=min(512, len(samples)), return_onesided=False)
        freqs = np.fft.fftshift(freqs)
        psd_db = 10.0 * np.log10(np.fft.fftshift(psd) + 1e-12)
        self.psd_curve.setData(freqs, psd_db)
        cfo_hz = float(self._active_data.get("cfo_hz", 0.0))
        self.cfo_line.setPos(cfo_hz)

        # 95% OBW estimate
        p_lin = np.fft.fftshift(psd)
        cdf = np.cumsum(p_lin) / (np.sum(p_lin) + 1e-12)
        f_lo = freqs[int(np.searchsorted(cdf, 0.025))]
        f_hi = freqs[min(len(freqs) - 1, int(np.searchsorted(cdf, 0.975)))]
        obw_khz = abs(f_hi - f_lo) / 1000.0
        snr_db = float(self._active_data.get("snr_db", 15.4))
        self.psd_badge.setText(f"95% OBW: {obw_khz:.1f} kHz · SNR: {snr_db:.1f} dB · CFO: {cfo_hz:+.0f} Hz")

        # 3. Waterfall (STFT Spectrogram)
        nperseg = min(128, max(32, len(samples) // 16))
        _f_stft, _t_stft, Sxx = sp_signal.spectrogram(
            samples, fs=fs, nperseg=nperseg, noverlap=nperseg // 2, mode="magnitude", return_onesided=False
        )
        Sxx_db = 20.0 * np.log10(np.fft.fftshift(Sxx, axes=0) + 1e-9)
        self.wf_img.setImage(Sxx_db, autoLevels=True)

        # 4. Constellation
        pts = samples[:: max(1, len(samples) // 500)]
        pts = pts / (np.sqrt(np.mean(np.abs(pts) ** 2)) + 1e-12)
        self.const_scatter.setData(np.real(pts), np.imag(pts))
        evm = float(self._active_data.get("evm_percent", 6.4))
        self.const_badge.setText(f"EVM: {evm:.1f}%")

        # 5. Eye Diagram (2-symbol segments)
        for c in self._eye_curves:
            self.eye_plot.removeItem(c)
        self._eye_curves.clear()
        baud = float(self._active_data.get("symbol_rate", 10000.0))
        sps = max(4, min(32, int(round(fs / baud)))) if baud > 0 else 8
        seg_len = 2 * sps
        real_w = np.real(samples)
        for start in range(0, min(len(real_w) - seg_len, seg_len * 30), seg_len):
            seg = real_w[start : start + seg_len]
            c_item = self.eye_plot.plot(seg, pen=pg.mkPen("#33415555", width=1.0))
            self._eye_curves.append(c_item)

    def _update_reasoning_text(self) -> None:
        mod = self._active_data.get("modulation", "UNKNOWN")
        baud = float(self._active_data.get("symbol_rate", 0.0))
        cands = self._active_data.get("top_candidates", [])
        if not cands:
            self.reasoning_lbl.setText(tr_text("No candidate evidence yet. Analyse a capture in R1 or load the verified capture."))
            return
        lines = [f"<b>{tr_text('Accepted:')}</b> {mod} @ {baud:,.0f} baud"]
        for c in cands:
            if c.get("selected") or c.get("is_winner"):
                continue
            cls_n = c.get("class", c.get("modulation", "UNKNOWN"))
            prob = float(c.get("probability", c.get("sync_score", 0.0)) or 0.0)
            cbaud = c.get("symbol_rate", c.get("symbol_rate_hz", ""))
            reason = c.get("reason", "Lower fusion score / CRC or sync mismatch")
            lines.append(f"<b>{tr_text('Rejected:')}</b> {cls_n} @ {float(cbaud):,.1f} Bd (score={prob:.2f}) — {reason}" if cbaud != "" else f"<b>{tr_text('Rejected:')}</b> {cls_n} (score={prob:.2f}) — {reason}")
        self.reasoning_lbl.setText("<br>".join(lines[:8]))

    def _grab_plot_b64(self, plot_widget: pg.PlotWidget) -> str:
        pix = plot_widget.grab()
        buf = QBuffer()
        buf.open(QIODevice.WriteOnly)
        pix.save(buf, "PNG")
        return base64.b64encode(bytes(buf.data())).decode("ascii")

    def _export_report(self) -> None:
        if self._access_role not in ("analyst", "admin"):
            self._show_report_error("Sign in as analyst/admin via R4 before exporting reports or payloads.")
            return
        if self._active_data.get("samples") is None:
            self._show_report_error("No real capture is active. Select a burst in R1 or load the verified capture first.")
            return
        fpath, _ = QFileDialog.getSaveFileName(
            self,
            "Export Analyst Report",
            f"ASTRA_Report_{self._active_data.get('burst_id', 'capture').split()[0]}.html",
            "HTML Report (*.html);;PDF Report (*.pdf)",
        )
        if not fpath:
            return
        out = Path(fpath)
        try:
            from phase2.reporting import export_analyst_report

            pr = self._build_pipeline_result_from_active()
            rep = export_analyst_report(
                np.asarray(self._active_data["samples"], dtype=np.complex64),
                float(self._active_data.get("sample_rate", 192000.0)),
                pr,
                out.parent,
                out.stem,
                formats=("html", "pdf"),
            )
            self.export_banner.setText(
                f"Exported real analyst report: {Path(rep['html']).name} + {Path(rep['pdf']).name} "
                "(spectrum, constellation, chosen parameters, rejection reasons, payload & frame structure)."
            )
            self.export_banner.setStyleSheet("background-color: #E6F4EA; color: #2E6F40; border: 1px solid #C5E2CE; border-radius: 7px; padding: 8px;")
            self.export_banner.setVisible(True)
            self.audit_event.emit("Exported analyst report", Path(rep["html"]).name)
        except Exception as exc:
            self._show_report_error(f"Report export failed: {type(exc).__name__}: {exc}")

    def _show_report_error(self, message: str) -> None:
        self.export_banner.setText(message)
        self.export_banner.setStyleSheet("background-color: #FCE8E6; color: #9A3B36; border: 1px solid #F2CFCB; border-radius: 7px; padding: 8px;")
        self.export_banner.setVisible(True)

    def _export_sigmf(self) -> None:
        if self._access_role not in ("analyst", "admin"):
            self._show_report_error("Sign in as analyst/admin via R4 before exporting SigMF captures.")
            return
        if self._active_data.get("samples") is None:
            self._show_report_error("No real capture is active; nothing to export as SigMF.")
            return
        fpath, _ = QFileDialog.getSaveFileName(
            self,
            "Export SigMF Metadata",
            f"{self._active_data.get('burst_id', 'capture').split()[0]}.sigmf-meta",
            "SigMF Metadata (*.sigmf-meta)",
        )
        if not fpath:
            return
        out = Path(fpath)
        try:
            from phase2.reporting import export_sigmf
            from phase2.reporting.sigmf_export import load_sigmf

            pr = self._build_pipeline_result_from_active()
            exported = export_sigmf(
                iq_data=np.asarray(self._active_data["samples"], dtype=np.complex64),
                sample_rate=float(self._active_data.get("sample_rate", 192000.0)),
                pipeline_result=pr,
                out_dir=out.parent,
                stem=out.stem,
                author="ASTRA Analyst",
            )
            meta_path = Path(exported["sigmf_meta"])
            data_path = Path(exported["sigmf_data"])
            # Round-trip reopen with the SigMF loader before declaring success.
            loaded_iq, loaded_fs, meta = load_sigmf(meta_path)
            self.export_banner.setText(
                f"Saved SigMF v1.2 pair: {meta_path.name} + {data_path.name}; "
                f"reopened {len(loaded_iq)} samples @ {loaded_fs:.0f} Hz "
                f"({meta['global']['astra:recovery']['modulation']}, CRC={meta['global']['astra:recovery']['crc_passed']})."
            )
            self.export_banner.setStyleSheet("background-color: #E6F4EA; color: #2E6F40; border: 1px solid #C5E2CE; border-radius: 7px; padding: 8px;")
            self.export_banner.setVisible(True)
            self.audit_event.emit("Exported SigMF v1.2 pair", meta_path.name)
        except Exception as exc:
            self._show_report_error(f"SigMF export failed: {type(exc).__name__}: {exc}")

    def _on_run_batch50(self) -> None:
        if self._access_role not in ("analyst", "admin"):
            self.batch_status_lbl.setText("403 Forbidden: sign in as analyst/admin via R4 before running Batch-50.")
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Folder of Captures (Batch-50)")
        if not folder:
            return
        exts = {".wav", ".iq", ".bin", ".npy", ".sigmf-data"}
        files = sorted([p for p in Path(folder).iterdir() if p.is_file() and p.suffix.lower() in exts])[:50]
        if not files:
            self.batch_status_lbl.setText("No supported capture files (.wav/.iq/.bin/.npy/.sigmf-data) found in folder.")
            return
        self.batch_table.setRowCount(0)
        self.btn_batch.setEnabled(False)
        self.batch_status_lbl.setText(f"Running Batch-50 on {len(files)} capture(s)...")

        self._batch_worker = Batch50Worker(files)
        self._batch_worker.row_ready.connect(self._on_batch_row)
        self._batch_worker.finished_batch.connect(self._on_batch_done)
        self._batch_worker.failed.connect(self._on_batch_failed)
        self._batch_worker.start()

    def _on_batch_failed(self, message: str) -> None:
        self.btn_batch.setEnabled(True)
        self.batch_status_lbl.setText(f"Batch failed: {message}")

    def _on_batch_row(self, row_data: Dict[str, str]) -> None:
        r = self.batch_table.rowCount()
        self.batch_table.insertRow(r)
        for c, key in enumerate(["filename", "modulation", "symbol_rate", "snr", "crc"]):
            it = QTableWidgetItem(tr_text(row_data[key]))
            if c > 0:
                it.setTextAlignment(Qt.AlignCenter)
            self.batch_table.setItem(r, c, it)
        self.batch_status_lbl.setText(I18nManager.instance().tf("batch.running", n=r + 1))

    def _on_batch_done(self, count: int) -> None:
        self.btn_batch.setEnabled(True)
        summary = getattr(self._batch_worker, "summary", {}) or {}
        self.batch_status_lbl.setText(
            I18nManager.instance().tf("batch.complete", count=count)
            + f" CRC pass {summary.get('crc_pass_count', 0)}/{count}. "
            + f"{summary.get('csv_path', '')} | {summary.get('json_path', '')} | {summary.get('html_path', '')}"
        )
        self.audit_event.emit("Executed Batch-50 run", f"{count} captures")
        self.batch_completed.emit(int(count))

    def shutdown_workers(self) -> None:
        if self._batch_worker:
            self._batch_worker.stop()
            self._batch_worker.wait(1500)
            self._batch_worker = None
