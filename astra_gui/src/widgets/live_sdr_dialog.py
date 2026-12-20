"""
ASTRA Live OTA KiwiSDR Capture Dialog.
Streams live complex I/Q over WebSocket (ws:// / wss://) from a KiwiSDR receiver.
"""

from __future__ import annotations

import asyncio
import time
from typing import List, Optional, Tuple

import numpy as np
import websockets
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)
from scipy import signal as sp_signal

from ..core.task_manager import TaskManager

FS_KIWI = 12000.0

PRESET_BANDS: List[Tuple[str, float, float, int]] = [
    ("Custom Frequency", 7074.0, 300.0, 16),
    ("80m Dig-1 (3575.29 kHz)", 3575.29, 250.0, 24),
    ("80m Dig-2 (3575.87 kHz)", 3575.87, 250.0, 24),
    ("40m Dig (7068.19 kHz)", 7068.19, 300.0, 16),
    ("40m FT8 (7074.00 kHz)", 7074.0, 300.0, 16),
    ("DDH47 RTTY (147.30 kHz)", 147.3, 300.0, 24),
    ("DDK2 RTTY (4583.00 kHz)", 4583.0, 600.0, 12),
    ("DCF77 Time (77.50 kHz)", 77.5, 200.0, 24),
    ("NAVTEX (518.00 kHz)", 518.0, 400.0, 12),
]

DEFAULT_HOSTS = [
    "hasenberg01.kiwisdr.ch",
    "hasenberg02.kiwisdr.ch",
    "altstetten01.kiwisdr.ch",
    "hasenberg03.kiwisdr.ch",
]


async def _capture_kiwi_iq(
    host: str,
    freq_khz: float,
    seconds: float = 5.5,
    max_samples: int = 65536,
) -> np.ndarray:
    """Connects to KiwiSDR (wss:// or ws:// if port specified) and captures complex I/Q."""
    clean_host = host.strip()
    if clean_host.startswith("ws://") or clean_host.startswith("wss://"):
        scheme, host_port = clean_host.split("://", 1)
    elif ":" in clean_host:
        scheme, host_port = "ws", clean_host
    else:
        scheme, host_port = "wss", clean_host

    origin_scheme = "https" if scheme == "wss" else "http"
    ts = int(time.time())
    uri = f"{scheme}://{host_port}/kiwi/{ts}/SND"
    headers = {
        "Origin": f"{origin_scheme}://{host_port}",
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    }

    samples: List[complex] = []
    async with websockets.connect(
        uri, additional_headers=headers, open_timeout=10, close_timeout=2
    ) as ws:
        await ws.send("SET auth t=kiwi p=#")
        await ws.send("SET ident_user=astra")
        t_end = time.time() + seconds
        ready = False
        while time.time() < t_end and len(samples) < max_samples:
            try:
                msg = await asyncio.wait_for(ws.recv(), timeout=2.0)
            except asyncio.TimeoutError:
                break
            if isinstance(msg, bytes):
                if not ready and msg.startswith(b"MSG aud"):
                    await ws.send("SET AR OK in=12000 out=12000")
                    await ws.send("SET compression=0")
                    await ws.send(f"SET mod=iq low_cut=-6000 high_cut=6000 freq={freq_khz:.2f}")
                    await ws.send("SET agc=1 hang=0 thresh=-100 slope=6 decay=1000 manGain=50")
                    await ws.send("SET keepalive")
                    ready = True
                elif msg.startswith(b"SND"):
                    hdr_len = 20 if (len(msg) - 20) % 4 == 0 else 10
                    pcm = np.frombuffer(msg[hdr_len:], dtype=">i2")
                    if len(pcm) >= 2 and len(pcm) % 2 == 0:
                        iq = pcm[0::2].astype(np.float32) + 1j * pcm[1::2].astype(np.float32)
                        samples.extend(iq)
    return np.array(samples[:max_samples], dtype=np.complex64)


def _isolate_narrowband(
    iq: np.ndarray,
    fs: float = FS_KIWI,
    bw_hz: float = 300.0,
    decim: int = 16,
) -> Tuple[np.ndarray, float, float, float]:
    """Shifts strongest active carrier to 0 Hz, filters, and decimates."""
    iq = iq - np.mean(iq)
    if decim <= 1:
        return iq.astype(np.complex64), 0.0, 0.0, fs

    freqs, psd = sp_signal.welch(iq, fs=fs, nperseg=min(2048, len(iq)), return_onesided=False)
    freqs = np.fft.fftshift(freqs)
    psd = np.fft.fftshift(psd)

    valid = np.abs(freqs) > 40.0
    noise_floor = float(np.median(psd[valid])) + 1e-12
    peak_idx = int(np.argmax(np.where(valid, psd, 0.0)))
    f_peak = float(freqs[peak_idx])
    snr_est_db = float(10.0 * np.log10((psd[peak_idx] + 1e-12) / noise_floor))

    n = np.arange(len(iq), dtype=np.float64)
    bb = iq * np.exp(-1j * 2.0 * np.pi * (f_peak / fs) * n).astype(np.complex64)

    cutoff = min(0.45, (bw_hz / 2.0) / (fs / 2.0))
    sos = sp_signal.butter(5, cutoff, btype="low", output="sos")
    bb_filt = sp_signal.sosfiltfilt(sos, bb).astype(np.complex64)
    iq_dec = bb_filt[::decim]
    return iq_dec, f_peak, snr_est_db, fs / decim


class LiveKiwiSDRDialog(QDialog):
    """Modal dialog for streaming live OTA I/Q from a KiwiSDR receiver."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Live OTA Stream — KiwiSDR Broadcaster")
        self.setMinimumWidth(440)
        self.setStyleSheet("""
            QDialog { background-color: #10141d; color: #f0f4fc; }
            QLabel { color: #9bb0cf; font-size: 12px; }
            QComboBox, QDoubleSpinBox, QSpinBox {
                background-color: #181e2b; color: #f0f4fc;
                border: 1px solid #263043; border-radius: 4px; padding: 5px 8px;
            }
            QPushButton {
                background-color: #181e2b; color: #00d2ff;
                border: 1px solid #00d2ff; border-radius: 4px; padding: 6px 14px; font-weight: bold;
            }
            QPushButton:hover { background-color: #00d2ff; color: #0a0d14; }
            QPushButton:disabled { opacity: 0.5; color: #5d6d88; border-color: #263043; }
        """)

        self.task_manager = TaskManager()
        self.captured_iq: Optional[np.ndarray] = None
        self.captured_fs: float = FS_KIWI
        self.captured_label: str = ""
        self.captured_snr_db: float = 12.0
        self.captured_peak_hz: float = 0.0
        self.auto_analyze: bool = True
        self.continuous: bool = True
        self.stream_config: dict = {}

        self._build_ui()
        from astra_gui.src.core.i18n import I18nManager
        I18nManager.instance().retranslate(self)

    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(12)

        hdr = QLabel("STREAM LIVE OVER-THE-AIR I/Q FROM KIWISDR")
        hdr.setStyleSheet("color: #00d2ff; font-weight: bold; font-size: 13px; letter-spacing: 1px;")
        layout.addWidget(hdr)

        form = QFormLayout()
        form.setSpacing(8)

        self.host_combo = QComboBox()
        self.host_combo.setEditable(True)
        for h in DEFAULT_HOSTS:
            self.host_combo.addItem(h)
        form.addRow("KiwiSDR Host:", self.host_combo)

        self.preset_combo = QComboBox()
        for label, _, _, _ in PRESET_BANDS:
            self.preset_combo.addItem(label)
        self.preset_combo.setCurrentIndex(1)
        self.preset_combo.currentIndexChanged.connect(self._on_preset_changed)
        form.addRow("Band Preset:", self.preset_combo)

        self.freq_spin = QDoubleSpinBox()
        self.freq_spin.setRange(10.0, 30000.0)
        self.freq_spin.setDecimals(2)
        self.freq_spin.setSuffix(" kHz")
        self.freq_spin.setValue(PRESET_BANDS[1][1])
        form.addRow("Frequency:", self.freq_spin)

        self.bw_spin = QDoubleSpinBox()
        self.bw_spin.setRange(100.0, 12000.0)
        self.bw_spin.setDecimals(0)
        self.bw_spin.setSuffix(" Hz")
        self.bw_spin.setValue(PRESET_BANDS[1][2])
        form.addRow("Channel BW:", self.bw_spin)

        self.decim_spin = QSpinBox()
        self.decim_spin.setRange(1, 48)
        self.decim_spin.setValue(PRESET_BANDS[1][3])
        form.addRow("Decimation:", self.decim_spin)

        self.dur_spin = QDoubleSpinBox()
        self.dur_spin.setRange(2.0, 15.0)
        self.dur_spin.setDecimals(1)
        self.dur_spin.setSuffix(" s")
        self.dur_spin.setValue(5.5)
        form.addRow("Capture Duration:", self.dur_spin)

        self.chk_auto = QCheckBox("Run ASTRA analysis immediately after capture")
        self.chk_auto.setChecked(True)
        self.chk_auto.setStyleSheet("color: #64dfdf;")
        form.addRow("", self.chk_auto)

        self.chk_continuous = QCheckBox("Continuous burst stream (until STOP)")
        self.chk_continuous.setChecked(True)
        self.chk_continuous.setStyleSheet("color: #00e5a0;")
        form.addRow("", self.chk_continuous)

        layout.addLayout(form)

        self.status_lbl = QLabel("Ready to stream live I/Q.")
        self.status_lbl.setStyleSheet("color: #9bb0cf; font-size: 11px;")
        layout.addWidget(self.status_lbl)

        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setVisible(False)
        layout.addWidget(self.progress)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        self.btn_cancel = QPushButton("CANCEL")
        self.btn_cancel.clicked.connect(self.reject)
        btn_row.addWidget(self.btn_cancel)

        self.btn_stream = QPushButton("STREAM & CAPTURE")
        self.btn_stream.clicked.connect(self._start_stream)
        btn_row.addWidget(self.btn_stream)
        layout.addLayout(btn_row)

    def _on_preset_changed(self, idx: int):
        if 0 <= idx < len(PRESET_BANDS):
            _, freq_khz, bw_hz, decim = PRESET_BANDS[idx]
            if idx > 0:
                self.freq_spin.setValue(freq_khz)
                self.bw_spin.setValue(bw_hz)
                self.decim_spin.setValue(decim)

    def _start_stream(self):
        host = self.host_combo.currentText().strip()
        freq_khz = float(self.freq_spin.value())
        bw_hz = float(self.bw_spin.value())
        decim = int(self.decim_spin.value())
        dur_s = float(self.dur_spin.value())
        self.auto_analyze = self.chk_auto.isChecked()
        self.continuous = self.chk_continuous.isChecked()
        self.stream_config = {
            "host": host,
            "freq_khz": freq_khz,
            "bw_hz": bw_hz,
            "decim": decim,
            "dur_s": dur_s,
        }

        if not host:
            self.status_lbl.setText("Please enter a KiwiSDR host.")
            return

        self.btn_stream.setEnabled(False)
        self.progress.setVisible(True)
        self.status_lbl.setText(f"Connecting to {host} @ {freq_khz:.2f} kHz...")

        def worker_fn():
            iq_raw = asyncio.run(_capture_kiwi_iq(host, freq_khz, seconds=dur_s))
            if len(iq_raw) < 2048:
                raise RuntimeError(f"Captured too few samples ({len(iq_raw)}). Host may be busy or unreachable.")
            iq_nb, f_peak, snr_db, fs_eff = _isolate_narrowband(iq_raw, fs=FS_KIWI, bw_hz=bw_hz, decim=decim)
            return iq_nb, fs_eff, f_peak, snr_db

        def on_ok(res):
            iq_nb, fs_eff, f_peak, snr_db = res
            self.captured_iq = iq_nb
            self.captured_fs = fs_eff
            self.captured_snr_db = float(snr_db)
            self.captured_peak_hz = float(f_peak)
            self.captured_label = f"KIWI_{host}_{freq_khz:.2f}kHz.iq"
            self.progress.setVisible(False)
            self.status_lbl.setText(
                f"Captured {len(iq_nb)} samples @ {fs_eff:.0f} Hz (Peak {f_peak:+.1f} Hz, SNR ~{snr_db:.1f} dB)"
            )
            self.accept()

        def on_err(err_msg, _tb):
            self.progress.setVisible(False)
            self.btn_stream.setEnabled(True)
            self.status_lbl.setText(f"Stream failed: {err_msg}")
            self.status_lbl.setStyleSheet("color: #ff88a3; font-size: 11px;")

        self.task_manager.start_task("KiwiSDR_Live_Capture", worker_fn, on_result=on_ok, on_error=on_err)
