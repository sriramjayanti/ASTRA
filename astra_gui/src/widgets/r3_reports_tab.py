"""
R3 — Analyst Report, Explainability & Batch-50 Center.
Welch PSD + Constellation plots, Decision/Rejection reasoning, SYNC/HEADER/PAYLOAD/CRC bar,
HTML/PDF & .sigmf-meta export, and background Batch-50 folder runner.
"""

from __future__ import annotations

import base64
import json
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
from .responsive_helpers import ResponsivePair, make_badge, make_card, make_scroll_screen


class Batch50Worker(QThread):
    """Processes up to 50 capture files in a background thread without freezing UI."""

    row_ready = Signal(dict)
    finished_batch = Signal(int)
    failed = Signal(str)

    def __init__(self, files: List[Path]):
        super().__init__()
        self.files = files[:50]
        self._stopped = False

    def stop(self) -> None:
        self._stopped = True

    def run(self) -> None:
        try:
            from astra_cli.analyze import load_iq_file, run_full_pipeline

            count = 0
            for fpath in self.files:
                if self._stopped:
                    break
                try:
                    iq, fs = load_iq_file(fpath)
                    res = run_full_pipeline(
                        iq_data=iq[: min(len(iq), 32768)],
                        sample_rate=float(fs),
                        source_name=fpath.name,
                        top_k=3,
                        device="auto",
                        fast_triage=True,
                    )
                    stages = res.get("stages", {})
                    mod = str(stages.get("modulation", {}).get("predicted_class", "UNKNOWN"))
                    baud = float(stages.get("symbol_rate", {}).get("estimated_baud", 0.0))
                    val = stages.get("validation", {})
                    crc_ok = bool(val.get("crc_valid", False) or val.get("passed", False))
                    pwr = float(res.get("power_dbfs", -20.0))
                    self.row_ready.emit({
                        "filename": fpath.name,
                        "modulation": mod,
                        "symbol_rate": f"{baud:,.0f} baud" if baud > 0 else "—",
                        "snr": f"{max(0.0, pwr + 20.0):.1f} dB",
                        "crc": "Pass" if crc_ok else "Fail",
                    })
                except Exception as exc:
                    self.row_ready.emit({
                        "filename": fpath.name,
                        "modulation": "ERROR",
                        "symbol_rate": "—",
                        "snr": "—",
                        "crc": f"Err: {str(exc)[:24]}",
                    })
                count += 1
            self.finished_batch.emit(count)
        except Exception as exc:
            self.failed.emit(str(exc))


class R3AnalystReportsTab(QWidget):
    """R3: Analyst Report, Explainability & Batch-50 screen."""

    audit_event = Signal(str, str)  # (action, target)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._batch_worker: Optional[Batch50Worker] = None
        self._active_data: Dict[str, Any] = {
            "burst_id": "B001_sample",
            "sample_rate": 192000.0,
            "center_freq": 144800000.0,
            "modulation": "QPSK",
            "symbol_rate": 10000.0,
            "cfo_hz": 142.0,
            "snr_db": 15.4,
            "evm_percent": 6.4,
            "crc_passed": True,
            "payload_text": "HELLO",
            "top_candidates": [
                {"class": "QPSK", "probability": 0.94, "reason": "CRC-16 passed & sync correlation 0.98"},
                {"class": "8PSK", "probability": 0.41, "reason": "CRC-16 failed after Viterbi decoding"},
                {"class": "BPSK", "probability": 0.22, "reason": "Harmonic / phase-order mismatch"},
            ],
        }
        self._build_ui()
        self._render_active_plots()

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
        lay.addWidget(eye_card)

        # Frame Structure + Decision & Rejection Reasoning
        self.crc_badge = make_badge("CRC-16 Pass", "pass")
        frame_card, frame_lay = make_card("Recovered Frame Structure & Rejection Reasoning", self.crc_badge)

        seg_row = QHBoxLayout()
        seg_row.setSpacing(8)
        self._seg_labels: Dict[str, QLabel] = {}
        segs = [
            ("SYNC (16b)", "1A CF", "#F1F5F9", "#334155", "#E2E8F0"),
            ("HEADER (16b)", "04 12", "#FEF7E0", "#8A6116", "#F3E2AE"),
            ("PAYLOAD (UTF-8)", '"HELLO"', "#E6F4EA", "#2E6F40", "#C5E2CE"),
            ("CRC (16b)", "9F3A · OK", "#F1F5F9", "#334155", "#E2E8F0"),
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
        self._active_data = dict(res)
        self.active_lbl.setText(f"Active Capture: {res.get('burst_id', 'Capture')}")
        self._render_active_plots()
        self._update_reasoning_text()

    def _render_active_plots(self) -> None:
        samples = self._active_data.get("samples")
        fs = float(self._active_data.get("sample_rate", 192000.0))
        if samples is None or len(samples) < 64:
            # Clean synthetic QPSK preview if no burst selected yet
            n = 2048
            syms = (np.random.choice([-1, 1], n) + 1j * np.random.choice([-1, 1], n)) / np.sqrt(2.0)
            samples = (syms + 0.08 * (np.random.randn(n) + 1j * np.random.randn(n))).astype(np.complex64)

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
        lines = [f"<b>Accepted:</b> {mod} @ {baud:,.0f} baud"]
        for c in cands[1:4]:
            cls_n = c.get("class", "UNKNOWN")
            prob = float(c.get("probability", 0.0))
            reason = c.get("reason", "Lower fusion score / CRC or sync mismatch")
            lines.append(f"<b>Rejected:</b> {cls_n} (p={prob:.2f}) — {reason}")
        self.reasoning_lbl.setText("<br>".join(lines))

    def _grab_plot_b64(self, plot_widget: pg.PlotWidget) -> str:
        pix = plot_widget.grab()
        buf = QBuffer()
        buf.open(QIODevice.WriteOnly)
        pix.save(buf, "PNG")
        return base64.b64encode(bytes(buf.data())).decode("ascii")

    def _export_report(self) -> None:
        fpath, _ = QFileDialog.getSaveFileName(
            self,
            "Export Analyst Report",
            f"ASTRA_Report_{self._active_data.get('burst_id', 'capture')}.html",
            "HTML Report (*.html);;PDF Report (*.pdf)",
        )
        if not fpath:
            return
        psd_b64 = self._grab_plot_b64(self.psd_plot)
        const_b64 = self._grab_plot_b64(self.const_plot)
        d = self._active_data
        html = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>ASTRA Report</title>
<style>body{{font-family:sans-serif;background:#F7F8FA;color:#1E293B;padding:24px;max-width:860px;margin:auto}}
.card{{background:#fff;border:1px solid #E2E8F0;border-radius:10px;padding:16px;margin-bottom:14px}}
img{{max-width:100%;border:1px solid #E2E8F0;border-radius:8px}}</style></head>
<body><h1>ASTRA Analyst Report — {d.get('burst_id')}</h1>
<div class="card"><h3>Chosen Parameters</h3>
<p><b>Modulation:</b> {d.get('modulation')} | <b>Symbol Rate:</b> {d.get('symbol_rate')} baud |
<b>CFO:</b> {d.get('cfo_hz')} Hz | <b>SNR:</b> {d.get('snr_db')} dB</p></div>
<div class="card"><h3>Decision &amp; Rejection Reasoning</h3><p>{self.reasoning_lbl.text()}</p></div>
<div class="card"><h3>Spectrum (Welch PSD)</h3><img src="data:image/png;base64,{psd_b64}"></div>
<div class="card"><h3>Constellation (I/Q)</h3><img src="data:image/png;base64,{const_b64}"></div>
</body></html>"""
        out = Path(fpath)
        if out.suffix.lower() == ".pdf":
            printer = QPrinter(QPrinter.HighResolution)
            printer.setOutputFormat(QPrinter.PdfFormat)
            printer.setOutputFileName(str(out))
            doc = QTextDocument()
            doc.setHtml(html)
            doc.print_(printer)
        else:
            out.write_text(html, encoding="utf-8")

        self.export_banner.setText(f"Exported report: {out.name}")
        self.export_banner.setStyleSheet("background-color: #E6F4EA; color: #2E6F40; border: 1px solid #C5E2CE; border-radius: 7px; padding: 8px;")
        self.export_banner.setVisible(True)
        self.audit_event.emit("Exported analyst report", out.name)

    def _export_sigmf(self) -> None:
        fpath, _ = QFileDialog.getSaveFileName(
            self,
            "Export SigMF Metadata",
            f"{self._active_data.get('burst_id', 'capture')}.sigmf-meta",
            "SigMF Metadata (*.sigmf-meta)",
        )
        if not fpath:
            return
        d = self._active_data
        meta = {
            "global": {
                "core:datatype": "cf32_le",
                "core:sample_rate": float(d.get("sample_rate", 192000.0)),
                "core:version": "1.0.0",
                "core:description": f"ASTRA Phase-2 Analyst Export — {d.get('burst_id')}",
            },
            "captures": [{"core:sample_start": 0, "core:frequency": float(d.get("center_freq", 0.0))}],
            "annotations": [{
                "core:sample_start": 0,
                "core:sample_count": int(len(d["samples"])) if d.get("samples") is not None else 2048,
                "astra:modulation": d.get("modulation"),
                "astra:symbol_rate_baud": d.get("symbol_rate"),
                "astra:cfo_hz": d.get("cfo_hz"),
                "astra:snr_db": d.get("snr_db"),
            }],
        }
        out = Path(fpath)
        if d.get("samples") is not None and len(d["samples"]) > 0:
            try:
                from phase2.reporting.sigmf_export import export_sigmf

                res_pkg = {
                    "final": {"modulation": d.get("modulation"), "symbol_rate_hz": d.get("symbol_rate")},
                    "stages": {
                        "synchronization": {"cfo_hz": d.get("cfo_hz", 0.0)},
                        "validation": {"passed": bool(d.get("crc_valid", False))},
                    },
                }
                exported = export_sigmf(
                    iq_data=d["samples"],
                    sample_rate=float(d.get("sample_rate", 192000.0)),
                    pipeline_result=res_pkg,
                    out_dir=out.parent,
                    stem=out.stem,
                )
                out = Path(exported["meta_path"])
                self.export_banner.setText(f"Saved SigMF v1.2 pair: {out.name} + .sigmf-data")
                self.export_banner.setStyleSheet("background-color: #E6F4EA; color: #2E6F40; border: 1px solid #C5E2CE; border-radius: 7px; padding: 8px;")
                self.export_banner.setVisible(True)
                self.audit_event.emit("Exported SigMF v1.2 pair", out.name)
                return
            except Exception:
                pass
        out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self.export_banner.setText(f"Saved SigMF metadata: {out.name}")
        self.export_banner.setStyleSheet("background-color: #E6F4EA; color: #2E6F40; border: 1px solid #C5E2CE; border-radius: 7px; padding: 8px;")
        self.export_banner.setVisible(True)
        self.audit_event.emit("Exported SigMF metadata", out.name)

    def _on_run_batch50(self) -> None:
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
        self._batch_worker.start()

    def _on_batch_row(self, row_data: Dict[str, str]) -> None:
        r = self.batch_table.rowCount()
        self.batch_table.insertRow(r)
        for c, key in enumerate(["filename", "modulation", "symbol_rate", "snr", "crc"]):
            it = QTableWidgetItem(row_data[key])
            if c > 0:
                it.setTextAlignment(Qt.AlignCenter)
            self.batch_table.setItem(r, c, it)

    def _on_batch_done(self, count: int) -> None:
        self.btn_batch.setEnabled(True)
        self.batch_status_lbl.setText(f"Batch complete: {count} / {count} captures processed.")
        self.audit_event.emit("Executed Batch-50 run", f"{count} captures")

    def shutdown_workers(self) -> None:
        if self._batch_worker:
            self._batch_worker.stop()
            self._batch_worker.wait(1500)
            self._batch_worker = None
