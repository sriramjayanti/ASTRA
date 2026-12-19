"""
ASTRA Top Command Bar.
Contains title branding, capture telemetry, AUTO/EXPERT toggle, execution triggers, and demo launch button.
"""

from PySide6.QtWidgets import (
    QWidget, QHBoxLayout, QLabel, QPushButton, QComboBox, QFrame, QMenu
)
from PySide6.QtCore import Signal, Qt
from typing import Optional
from pathlib import Path
import json

from ..theme.theme_manager import ThemeManager


class TopBarWidget(QWidget):
    """Top command bar for ASTRA Desktop Workstation."""

    analyze_clicked = Signal()
    stop_clicked = Signal()
    demo_clicked = Signal()
    mode_toggled = Signal(str)      # "AUTO" or "EXPERT"
    open_capture_clicked = Signal()
    live_ota_clicked = Signal()
    export_report_clicked = Signal()
    mentor_demo_clicked = Signal()
    sample_selected = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.tm = ThemeManager.get_instance()
        self.setFixedHeight(54)
        self._build_ui()

    def _build_ui(self):
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 8, 16, 8)
        layout.setSpacing(12)

        # 1. Branding Title
        title_label = QLabel("ASTRA")
        title_label.setStyleSheet("""
            font-size: 18px;
            font-weight: 900;
            color: #1E293B;
            letter-spacing: 2px;
        """)
        layout.addWidget(title_label)

        sub_label = QLabel("SIGNAL INTELLIGENCE WORKSTATION")
        sub_label.setStyleSheet("font-size: 10px; font-weight: bold; color: #5d6d88; letter-spacing: 1px;")
        layout.addWidget(sub_label)

        # Separator
        layout.addWidget(self._create_separator())

        # 2. File Loading / Open Capture Dropdown (Dataset vs Live OTA KiwiSDR)
        self.btn_open = QPushButton("OPEN CAPTURE")
        open_menu = QMenu(self.btn_open)
        open_menu.setStyleSheet("""
            QMenu {
                background-color: #FFFFFF;
                color: #1E293B;
                border: 1px solid #E2E8F0;
                padding: 4px;
            }
            QMenu::item {
                padding: 6px 16px;
                border-radius: 3px;
            }
            QMenu::item:selected {
                background-color: #F1F5F9;
                color: #1E293B;
            }
        """)
        act_dataset = open_menu.addAction("Dataset / Capture File...")
        act_dataset.triggered.connect(self.open_capture_clicked.emit)
        act_live_ota = open_menu.addAction("Live OTA (KiwiSDR Broadcaster Stream)...")
        act_live_ota.triggered.connect(self.live_ota_clicked.emit)
        self.btn_open.setMenu(open_menu)
        layout.addWidget(self.btn_open)

        # Quick Load Sample Signals Dropdown
        self.sample_combo = QComboBox()
        self.sample_combo.setStyleSheet("""
            QComboBox {
                background-color: #FFFFFF;
                color: #1E293B;
                border: 1px solid #E2E8F0;
                border-radius: 6px;
                padding: 4px 10px;
                font-size: 11px;
                font-weight: 600;
            }
            QComboBox QAbstractItemView {
                background-color: #FFFFFF;
                color: #1E293B;
                selection-background-color: #F1F5F9;
                selection-color: #1E293B;
            }
        """)
        self.sample_combo.addItem("Select Test Signal...")
        self._populate_samples()
        self.sample_combo.currentIndexChanged.connect(self._on_sample_changed)
        layout.addWidget(self.sample_combo)

        # Capture Name & Telemetry Badge
        self.capture_badge = QLabel("No Capture Loaded")
        self.capture_badge.setStyleSheet("""
            background-color: #F1F5F9;
            color: #1E293B;
            border: 1px solid #E2E8F0;
            border-radius: 6px;
            padding: 4px 10px;
            font-size: 11px;
            font-weight: 600;
        """)
        layout.addWidget(self.capture_badge)

        self.telemetry_label = QLabel("")
        self.telemetry_label.setStyleSheet("color: #5d6d88; font-size: 11px;")
        layout.addWidget(self.telemetry_label)

        layout.addStretch()

        # 3. Mode Toggle (AUTO vs EXPERT)
        mode_label = QLabel("MODE:")
        mode_label.setStyleSheet("color: #9bb0cf; font-weight: bold; font-size: 11px;")
        layout.addWidget(mode_label)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["AUTO", "EXPERT"])
        self.mode_combo.currentTextChanged.connect(self.mode_toggled.emit)
        self.mode_combo.setStyleSheet("""
            QComboBox {
                background-color: #FFFFFF;
                color: #1E293B;
                border: 1px solid #E2E8F0;
                border-radius: 6px;
                padding: 4px 10px;
                font-weight: bold;
            }
        """)
        layout.addWidget(self.mode_combo)

        # PHASE 2 — MENTOR DEMONSTRATION entry (prominent; opens the evidence workspace)
        self.btn_mentor_demo = QPushButton("PHASE 2 — MENTOR DEMO")
        self.btn_mentor_demo.setObjectName("MentorDemoEntry")
        self.btn_mentor_demo.setToolTip(
            "Open the Phase 2 Mentor Connect 02 workspace: requirement overview, R1 live triage, "
            "R2 blind recovery benchmark and technical evidence."
        )
        self.btn_mentor_demo.setCursor(Qt.PointingHandCursor)
        self.btn_mentor_demo.setStyleSheet("""
            QPushButton#MentorDemoEntry {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #0b3b4a, stop:0.55 #145a6e, stop:1 #3a2a66);
                border: 1px solid #00d2ff;
                color: #d9fbff;
                border-radius: 4px;
                padding: 6px 14px;
                font-weight: 900;
                font-size: 11px;
                letter-spacing: 0.4px;
            }
            QPushButton#MentorDemoEntry:hover {
                background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                    stop:0 #00d2ff, stop:0.55 #1f7a9c, stop:1 #7b4bd8);
                border: 1px solid #ffffff;
                color: #04131a;
            }
            QPushButton#MentorDemoEntry:pressed {
                background-color: #062b3a;
                color: #9ff3ff;
            }
        """)
        self.btn_mentor_demo.clicked.connect(self.mentor_demo_clicked.emit)
        layout.addWidget(self.btn_mentor_demo)

        # 4. Action Buttons
        self.btn_demo = QPushButton("RUN DEMO ('hi hello')")
        self.btn_demo.setStyleSheet("""
            QPushButton {
                background-color: #212838;
                border: 1px solid #9d4edd;
                color: #f0f4fc;
                border-radius: 4px;
                padding: 6px 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #9d4edd;
                color: #ffffff;
            }
        """)
        self.btn_demo.clicked.connect(self.demo_clicked.emit)
        layout.addWidget(self.btn_demo)

        self.btn_analyze = QPushButton("ANALYZE")
        self.btn_analyze.setObjectName("PrimaryAction")
        self.btn_analyze.clicked.connect(self.analyze_clicked.emit)
        layout.addWidget(self.btn_analyze)

        self.btn_stop = QPushButton("STOP")
        self.btn_stop.setStyleSheet("""
            QPushButton {
                background-color: #38121f;
                border: 1px solid #ff0055;
                color: #ff88a3;
                border-radius: 4px;
                padding: 6px 14px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #ff0055;
                color: #ffffff;
            }
        """)
        self.btn_stop.clicked.connect(self.stop_clicked.emit)
        layout.addWidget(self.btn_stop)

        self.btn_export = QPushButton("EXPORT REPORT")
        self.btn_export.setStyleSheet("""
            QPushButton {
                background-color: #162436;
                border: 1px solid #64dfdf;
                color: #64dfdf;
                border-radius: 4px;
                padding: 6px 12px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #64dfdf;
                color: #0a0d14;
            }
        """)
        self.btn_export.clicked.connect(self.export_report_clicked.emit)
        layout.addWidget(self.btn_export)

    def _create_separator(self) -> QFrame:
        sep = QFrame()
        sep.setFrameShape(QFrame.VLine)
        sep.setStyleSheet("color: #E2E8F0;")
        return sep

    def _populate_samples(self):
        manifest_path = Path("test_signals/MANIFEST.json")
        if manifest_path.exists():
            try:
                with open(manifest_path, "r", encoding="utf-8") as f:
                    manifest = json.load(f)
                for item in manifest:
                    fname = item.get("filename", "")
                    payload = item.get("expected_payload")
                    mod = item.get("modulation", "")
                    label = f"{fname} [{mod}]"
                    if payload:
                        label += f" ('{payload[:15]}')"
                    full_path = str((Path("test_signals") / fname).resolve())
                    self.sample_combo.addItem(label, full_path)
            except Exception:
                pass

    def _on_sample_changed(self, idx: int):
        if idx > 0:
            fpath = self.sample_combo.itemData(idx)
            if fpath:
                self.sample_selected.emit(fpath)

    def update_capture_info(self, name: str, sample_rate: float, duration_s: float, mod: str = "", baud: float = 0.0):
        self.capture_badge.setText(name)
        info = f"SR: {sample_rate/1000:.1f} kHz | Dur: {duration_s:.3f}s"
        if mod:
            info += f" | Mod: {mod}"
        if baud > 0:
            info += f" | Baud: {baud:,.0f}"
        self.telemetry_label.setText(info)
