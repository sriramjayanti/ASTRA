"""
ASTRA Live Capture Dialog (R1).

Provides UI inputs for KiwiSDR (wss://), Declared HTTPS SigMF, or Local OTA
Replay captures (host, frequency, duration, sample rate, TLS, fallback file),
executes streaming + burst detection in a background QThread, and returns the
captured IQ + Path A Rapid Triage results to the main workstation.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)


_PRESETS = [
    ("[SYNTHETIC TEST CAPTURE] 2-FSK 14085 kHz (full_verification_suite)", 14085.0, 12000.0, "full_verification_suite/2fsk_snr20db_v3.wav"),
    ("[SYNTHETIC TEST CAPTURE] BPSK 14074 kHz (full_verification_suite)", 14074.0, 12000.0, "full_verification_suite/bpsk_snr20db_v3.wav"),
    ("[SYNTHETIC TEST CAPTURE] BPSK 14070 kHz (full_verification_suite)", 14070.0, 12000.0, "full_verification_suite/bpsk_snr20db_v3.wav"),
    ("[SYNTHETIC TEST CAPTURE] QPSK 433.92 MHz (test_signals)", 433920.0, 192000.0, "test_signals/signal_01_qpsk_telemetry.sigmf-data"),
]


class LiveCaptureWorker(QThread):
    """Runs live KiwiSDR / HTTPS SigMF / OTA capture & burst triage off the UI thread."""

    status_updated = Signal(str)
    completed = Signal(dict)
    failed = Signal(str)

    def __init__(self, params: Dict[str, Any], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.params = params
        self._source: Any = None
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True
        if self._source is not None:
            try:
                self._source.close()
            except Exception:
                pass

    def run(self) -> None:
        try:
            from phase2.sources import DeclaredOTASource, KiwiSDRConfig, KiwiSDRStreamSource
            from phase2.streaming import IQRingBuffer, StreamingBurstDetector
            from phase2.triage import RapidTriageEngine

            mode = self.params["source_type"]
            duration_s = float(self.params["duration_s"])
            fs = float(self.params["sample_rate_hz"])
            freq_khz = float(self.params["freq_khz"])
            fallback_str = self.params.get("fallback_path", "").strip()
            fallback_path = Path(fallback_str) if fallback_str else None
            chunk_samples = 4096 if fs <= 48000 else 8192
            target_samples = max(chunk_samples, int(round(duration_s * fs)))
            max_chunks = max(1, (target_samples + chunk_samples - 1) // chunk_samples)

            if mode == "kiwisdr":
                host = self.params["host"].strip()
                if not host:
                    raise ValueError("Please enter a KiwiSDR hostname (or switch to Local OTA Replay).")
                self.status_updated.emit(f"Connecting to KiwiSDR {host} @ {freq_khz:.1f} kHz...")
                # Never silently fall back to a synthetic/local file and call it live.
                # A KiwiSDR connection failure is reported honestly as a failure.
                self._source = KiwiSDRStreamSource(
                    KiwiSDRConfig(
                        host=host,
                        port=int(self.params["port"]),
                        use_tls=bool(self.params["use_tls"]),
                        freq_khz=freq_khz,
                        sample_rate_hz=fs,
                        source_id=f"live_kiwi_{int(freq_khz)}k",
                    ),
                    fallback_ota_path=None,
                    fallback_sample_rate_hz=fs,
                    chunk_samples=chunk_samples,
                )
            elif mode == "https_sigmf":
                meta_url = self.params["sigmf_meta_url"].strip()
                data_url = self.params["sigmf_data_url"].strip()
                if not meta_url or not data_url:
                    raise ValueError("Please provide both HTTPS .sigmf-meta and .sigmf-data URLs.")
                self.status_updated.emit("Fetching declared HTTPS SigMF capture...")
                self._source = DeclaredOTASource(
                    sigmf_meta_url=meta_url,
                    sigmf_data_url=data_url,
                    sample_rate_hint=fs,
                    center_freq_hz=freq_khz * 1000.0,
                    source_id="live_https_sigmf",
                    chunk_samples=chunk_samples,
                )
            else:
                if fallback_path is None or not fallback_path.is_file():
                    raise ValueError(f"Selected OTA file does not exist:\n{fallback_str}")
                self.status_updated.emit(f"Streaming OTA capture {fallback_path.name}...")
                self._source = DeclaredOTASource(
                    file_path=fallback_path,
                    sample_rate_hint=fs,
                    center_freq_hz=freq_khz * 1000.0,
                    source_id=f"ota_{fallback_path.stem}",
                    chunk_samples=chunk_samples,
                )

            ring = IQRingBuffer(capacity_samples=max(65536, min(2_000_000, target_samples)))
            detector = StreamingBurstDetector(threshold_db=4.0, min_burst_samples=2048, max_burst_samples=32768)
            bursts: List[Any] = []
            fallback_used = False
            actual_fs = fs
            chunks_read = 0

            for ch in self._source.stream_chunks(max_chunks=max_chunks):
                if self._cancelled:
                    return
                chunks_read += 1
                actual_fs = float(ch.sample_rate_hz)
                if ch.metadata.get("fallback_used"):
                    fallback_used = True
                ring.write(ch.samples)
                bursts.extend(detector.feed(ch))
                self.status_updated.emit(
                    f"Capturing... {ring.total_written:,} samples ({chunks_read}/{max_chunks} chunks)"
                )

            flushed = detector.flush()
            if flushed is not None:
                bursts.append(flushed)

            if ring.available == 0:
                raise RuntimeError("No IQ samples received from source.")

            captured_iq = ring.read_latest(min(ring.available, target_samples))

            # Run quick Path A triage across all detected bursts for the Burst Queue
            triage_summary: Optional[Dict[str, Any]] = None
            burst_queue: List[Dict[str, Any]] = []
            if bursts:
                self.status_updated.emit(
                    f"Triaging {len(bursts)} detected burst(s) (Path A) - first run loads models, up to ~15 s...")
                triage_eng = RapidTriageEngine(device="auto", top_k=3)
                for idx, b in enumerate(bursts[:25]):
                    if self._cancelled:
                        return
                    t_res = triage_eng.triage_burst(b)
                    t_dict = t_res.to_dict()
                    if idx == 0:
                        triage_summary = t_dict
                    b_samples = getattr(b, "samples", b)
                    b_fs = float(getattr(b, "sample_rate_hz", actual_fs))
                    burst_queue.append({
                        "burst_id": f"B-{idx + 1:02d}",
                        "samples": np.asarray(b_samples, dtype=np.complex64),
                        "sample_rate_hz": b_fs,
                        "sample_count": int(len(b_samples)),
                        "duration_ms": (len(b_samples) / b_fs * 1000.0) if b_fs > 0 else 0.0,
                        "snr_db": float(t_dict.get("estimated_snr_db", 0.0)),
                        "cfo_hz": float(t_dict.get("estimated_cfo_hz", 0.0)),
                        "modulation": str(t_dict.get("estimated_modulation", "UNKNOWN")),
                        "confidence": float(t_dict.get("confidence", 0.0)),
                        "symbol_rate_hz": float(t_dict.get("estimated_symbol_rate_hz", 0.0)),
                        "latency_ms": float(t_dict.get("triage_latency_ms", 0.0)),
                        "status": "QUEUED",
                    })

            cap_name = (
                f"LIVE_{mode}_{int(freq_khz)}kHz"
                + ("_FALLBACK" if fallback_used else "")
            )
            self.completed.emit({
                "name": cap_name,
                "samples": captured_iq,
                "sample_rate_hz": actual_fs,
                "burst_count": len(bursts),
                "burst_queue": burst_queue,
                "fallback_used": fallback_used,
                "triage": triage_summary,
                "auto_analyze": bool(self.params.get("auto_analyze", True)),
            })
        except Exception as exc:
            if not self._cancelled:
                self.failed.emit(str(exc))


class LiveCaptureDialog(QDialog):
    """Modal dialog configuring and launching a live KiwiSDR / SigMF / OTA capture."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("ASTRA — Live Signal Capture (R1)")
        self.setMinimumWidth(520)
        self.result_payload: Optional[Dict[str, Any]] = None
        self._worker: Optional[LiveCaptureWorker] = None
        self._apply_style()
        self._build_ui()
        self._on_source_changed(0)
        from astra_gui.src.core.i18n import I18nManager
        I18nManager.instance().retranslate(self)

    def _apply_style(self) -> None:
        self.setStyleSheet("""
            QDialog { background-color: #0e131d; color: #f0f4fc; }
            QLabel { color: #c5d4ea; font-size: 12px; }
            QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
                background-color: #181e2b;
                color: #f0f4fc;
                border: 1px solid #2b3852;
                border-radius: 4px;
                padding: 5px 8px;
            }
            QPushButton {
                background-color: #212838;
                color: #f0f4fc;
                border: 1px solid #324466;
                border-radius: 4px;
                padding: 6px 14px;
                font-weight: bold;
            }
            QPushButton:hover { border-color: #00d2ff; color: #00d2ff; }
        """)

    def _build_ui(self) -> None:
        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        header = QLabel("LIVE SDR / DECLARED OTA CAPTURE")
        header.setStyleSheet("font-size: 14px; font-weight: 900; color: #00e5a0; letter-spacing: 1px;")
        layout.addWidget(header)

        form = QFormLayout()
        form.setSpacing(8)

        self.source_combo = QComboBox()
        self.source_combo.addItem("KiwiSDR Live (wss://)", "kiwisdr")
        self.source_combo.addItem("Declared HTTPS SigMF", "https_sigmf")
        self.source_combo.addItem("Local file / OTA replay (Offline)", "ota_local")
        self.source_combo.currentIndexChanged.connect(self._on_source_changed)
        form.addRow("Source Type:", self.source_combo)

        self.preset_combo = QComboBox()
        for label, _, _, _ in _PRESETS:
            self.preset_combo.addItem(label)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        form.addRow("Signal Preset:", self.preset_combo)

        self.host_edit = QLineEdit(os.environ.get("ASTRA_KIWISDR_HOST", "kiwisdr.owdjim.gen.nz"))
        self.host_edit.setPlaceholderText("e.g. kiwisdr.owdjim.gen.nz (receive-only network SDR)")
        form.addRow("KiwiSDR Host:", self.host_edit)

        port_row = QHBoxLayout()
        self.port_spin = QSpinBox()
        self.port_spin.setRange(1, 65535)
        self.port_spin.setValue(8073)
        self.tls_check = QCheckBox("Use TLS (wss://)")
        self.tls_check.setChecked(False)
        port_row.addWidget(self.port_spin)
        port_row.addWidget(self.tls_check)
        form.addRow("Port / TLS:", port_row)

        self.freq_spin = QDoubleSpinBox()
        self.freq_spin.setRange(10.0, 6_000_000.0)
        self.freq_spin.setDecimals(2)
        self.freq_spin.setSuffix(" kHz")
        self.freq_spin.setValue(float(os.environ.get("ASTRA_KIWISDR_FREQ_KHZ", "14074")))
        form.addRow("Frequency:", self.freq_spin)

        self.duration_spin = QDoubleSpinBox()
        self.duration_spin.setRange(0.5, 60.0)
        self.duration_spin.setDecimals(1)
        self.duration_spin.setSuffix(" s")
        self.duration_spin.setValue(3.0)
        form.addRow("Capture Time (seconds):", self.duration_spin)

        self.fs_spin = QDoubleSpinBox()
        self.fs_spin.setRange(1000.0, 10_000_000.0)
        self.fs_spin.setDecimals(0)
        self.fs_spin.setSuffix(" Hz")
        self.fs_spin.setValue(12000.0)
        form.addRow("Sample Rate:", self.fs_spin)

        self.meta_url_edit = QLineEdit()
        self.meta_url_edit.setPlaceholderText("https://.../capture.sigmf-meta")
        form.addRow("SigMF Meta URL:", self.meta_url_edit)

        self.data_url_edit = QLineEdit()
        self.data_url_edit.setPlaceholderText("https://.../capture.sigmf-data")
        form.addRow("SigMF Data URL:", self.data_url_edit)

        fb_row = QHBoxLayout()
        default_fb = str((Path.cwd() / _PRESETS[0][3]).resolve())
        self.fallback_edit = QLineEdit(default_fb if Path(default_fb).is_file() else "")
        self.btn_browse = QPushButton("Browse")
        self.btn_browse.clicked.connect(self._on_browse_fallback)
        fb_row.addWidget(self.fallback_edit)
        fb_row.addWidget(self.btn_browse)
        form.addRow("Fallback / local capture file:", fb_row)

        self.auto_analyze_check = QCheckBox("Run full ASTRA analysis automatically after capture")
        self.auto_analyze_check.setChecked(True)
        form.addRow("", self.auto_analyze_check)

        layout.addLayout(form)

        self.status_label = QLabel("Ready. Receive-only mode.")
        self.status_label.setStyleSheet("color: #7da2d1; font-size: 11px;")
        layout.addWidget(self.status_label)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_cancel = QPushButton("Cancel")
        self.btn_cancel.clicked.connect(self._on_cancel)
        self.btn_start = QPushButton("START LIVE CAPTURE")
        self.btn_start.setStyleSheet("""
            QPushButton {
                background-color: #0f3a32;
                border: 1px solid #00e5a0;
                color: #00e5a0;
                padding: 7px 18px;
            }
            QPushButton:hover { background-color: #00e5a0; color: #0b1118; }
        """)
        self.btn_start.clicked.connect(self._on_start)
        btn_row.addWidget(self.btn_cancel)
        btn_row.addWidget(self.btn_start)
        layout.addLayout(btn_row)

    def _on_source_changed(self, _idx: int) -> None:
        mode = self.source_combo.currentData()
        is_kiwi = mode == "kiwisdr"
        is_sigmf = mode == "https_sigmf"
        self.host_edit.setEnabled(is_kiwi)
        self.port_spin.setEnabled(is_kiwi)
        self.tls_check.setEnabled(is_kiwi)
        self.meta_url_edit.setEnabled(is_sigmf)
        self.data_url_edit.setEnabled(is_sigmf)

    def _on_preset_changed(self, idx: int) -> None:
        if 0 <= idx < len(_PRESETS):
            _, freq_khz, fs_hz, rel_path = _PRESETS[idx]
            self.freq_spin.setValue(freq_khz)
            self.fs_spin.setValue(fs_hz)
            cand = (Path.cwd() / rel_path).resolve()
            if cand.is_file():
                self.fallback_edit.setText(str(cand))

    def _on_browse_fallback(self) -> None:
        fpath, _ = QFileDialog.getOpenFileName(
            self,
            "Select OTA / Fallback Capture",
            str(Path.cwd()),
            "IQ & Audio Signals (*.sigmf-data *.wav *.iq *.bin *.npy);;All Files (*.*)",
        )
        if fpath:
            self.fallback_edit.setText(fpath)

    def _on_start(self) -> None:
        params = {
            "source_type": self.source_combo.currentData(),
            "host": self.host_edit.text(),
            "port": self.port_spin.value(),
            "use_tls": self.tls_check.isChecked(),
            "freq_khz": self.freq_spin.value(),
            "duration_s": self.duration_spin.value(),
            "sample_rate_hz": self.fs_spin.value(),
            "sigmf_meta_url": self.meta_url_edit.text(),
            "sigmf_data_url": self.data_url_edit.text(),
            "fallback_path": self.fallback_edit.text(),
            "auto_analyze": self.auto_analyze_check.isChecked(),
        }
        self.btn_start.setEnabled(False)
        from astra_gui.src.core.i18n import tr_text
        self.status_label.setText(tr_text("Starting capture..."))
        self._worker = LiveCaptureWorker(params, parent=self)
        self._worker.status_updated.connect(lambda msg: self.status_label.setText(tr_text(msg)))
        self._worker.completed.connect(self._on_completed)
        self._worker.failed.connect(self._on_failed)
        self._worker.start()

    def _on_completed(self, payload: Dict[str, Any]) -> None:
        self.result_payload = payload
        self.accept()

    def _on_failed(self, err: str) -> None:
        from astra_gui.src.core.i18n import tr_text
        self.btn_start.setEnabled(True)
        self.status_label.setText(f"{tr_text('Error:')} {tr_text(err)}")
        QMessageBox.warning(self, tr_text("Live Capture Error"), tr_text(err))

    def _on_cancel(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(1500)
        self.reject()

    def closeEvent(self, event: Any) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait(1500)
        super().closeEvent(event)
