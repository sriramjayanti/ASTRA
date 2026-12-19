"""R1 — Live Signal Triage view.

Renders real R1 artifact data (recorded OTA replay sources + separate synthetic
reference) and replays captures through the real phase2/mentor_demo/r1_engine.py
in a QThread.  Nothing here is simulated: button states, progress, queue rows,
model probabilities, symbol-rate candidates and latency all come from the
artifact or from an actual engine run.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QBrush, QColor, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from . import tokens as T
from .charts import PowerChart, WaveformChart
from .common import (
    Banner,
    Card,
    EvidenceInspectDialog,
    KeyValueGrid,
    StatTile,
    StatusBadge,
    TypeBadge,
    fmt_baud,
    fmt_conf,
    fmt_hz,
    fmt_int,
    fmt_ms,
    fmt_rate,
    fmt_s,
    fmt_timestamp,
    make_button,
    open_folder_for,
    open_path_external,
    resolve_path,
    scroll_page,
)
from .loaders import (
    R1_ARTIFACT_NAME,
    R1_SOURCE_TYPE_OPTIONS,
    artifact_paths,
    discover_live_sdr_hint,
    discover_ota_captures,
    load_r1,
    normalize_r1_source,
    r1_display_statuses,
    r1_options_for_category,
    relpath,
)
from .workers import R1ReplayWorker

_STATE_COLORS = {
    "IDLE": T.TEXT_MUTED,
    "READY": T.CYAN,
    "PREPARING": T.CYAN,
    "LOADING MODELS": T.CYAN,
    "STREAMING": T.CYAN,
    "FINALIZING": T.CYAN,
    "RUNNING": T.CYAN,
    "COMPLETE": T.GREEN,
    "STOPPED": T.AMBER,
    "CANCELLED": T.AMBER,
    "ERROR": T.RED,
    "UNAVAILABLE": T.AMBER,
    "CLEARED": T.TEXT_MUTED,
}


def _state_badge_style(state: str) -> str:
    color = _STATE_COLORS.get(str(state).upper(), T.TEXT_MUTED)
    return (
        f"QLabel {{ color: {color}; background-color: {color}1a; border: 1px solid {color}; "
        f"border-radius: 9px; padding: 2px 10px; font-weight: 800; font-size: 10px; letter-spacing: 0.5px; }}"
    )


def _queue_status_color(status: Any) -> str:
    s = str(status or "").upper()
    if "READY" in s or "TRIAGED" in s or "COMPLETE" in s or "DONE" in s:
        return T.GREEN
    if "ANALYZ" in s or "PROCESS" in s:
        return T.CYAN
    if "QUEUE" in s or "DETECT" in s or "PENDING" in s:
        return T.AMBER
    if "ERROR" in s or "FAIL" in s:
        return T.RED
    return T.TEXT_SECONDARY


def _make_item(text: Any, color: str = T.TEXT, bold: bool = False, mono: bool = False, align=None) -> QTableWidgetItem:
    item = QTableWidgetItem("—" if text in (None, "") else str(text))
    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
    item.setForeground(QBrush(QColor(color)))
    if bold or mono:
        f = item.font()
        if bold:
            f.setBold(True)
        if mono:
            f.setFamily("Consolas")
        item.setFont(f)
    if align is not None:
        item.setTextAlignment(int(align))
    return item


def build_model_table(models: Dict[str, Any]) -> Tuple[List[str], List[List[str]], str]:
    """Builds the (Modulation | 1D ResNet | 2D CNN | Fusion) evidence table.

    Uses the real per-model probability distributions when the engine reported
    them; otherwise falls back to one row containing each model's Top-1
    prediction.  Returns (headers, rows, note).
    """
    headers = ["Modulation", "1D ResNet", "2D CNN", "Fusion"]
    m1 = models.get("1d") if isinstance(models, dict) else None
    m2 = models.get("2d") if isinstance(models, dict) else None
    mf = models.get("fusion") if isinstance(models, dict) else None

    def dist(m: Any) -> Dict[str, Optional[float]]:
        out: Dict[str, Optional[float]] = {}
        if isinstance(m, dict):
            for x in m.get("top_k") or []:
                if isinstance(x, dict) and x.get("modulation") is not None:
                    out[str(x["modulation"]).upper()] = x.get("probability")
        return out

    d1, d2, df = dist(m1), dist(m2), dist(mf)
    if d1 or d2 or df:
        mods: List[str] = []
        for d in (df, d1, d2):
            for k in d.keys():
                if k not in mods:
                    mods.append(k)
        # Any Top-1 labels not in a distribution are still included
        for m in (m1, m2, mf):
            if isinstance(m, dict) and m.get("label"):
                lbl = str(m["label"]).upper()
                if lbl not in mods:
                    mods.append(lbl)
        rows: List[List[str]] = []
        for mod in mods:
            row = [mod]
            for d, m in ((d1, m1), (d2, m2), (df, mf)):
                if mod in d:
                    row.append(fmt_conf(d[mod]))
                elif isinstance(m, dict) and str(m.get("label") or "").upper() == mod:
                    row.append(fmt_conf(m.get("confidence")))
                else:
                    row.append("—")
            rows.append(row)
        top1_parts = []
        for name, m in (("1D ResNet", m1), ("2D CNN", m2), ("Fusion", mf)):
            if isinstance(m, dict) and m.get("label"):
                top1_parts.append(f"{name} → {m.get('label')} ({fmt_conf(m.get('confidence'))})")
        note = (
            "Cell values are actual per-model probabilities for each modulation row. "
            + ("Top-1: " + " · ".join(top1_parts) + "." if top1_parts else "")
        )
        return headers, rows, note

    labels = []
    for name, m in (("1D ResNet", m1), ("2D CNN", m2), ("Fusion", mf)):
        if isinstance(m, dict) and m.get("label"):
            conf = fmt_conf(m.get("confidence"))
            labels.append(f"{m.get('label')} ({conf})" if conf != "—" else str(m.get("label")))
        else:
            labels.append("—")
    if any(x != "—" for x in labels):
        return headers, [["TOP-1 PREDICTION"] + labels], "Per-model Top-1 predictions from actual inference; full probability vectors were not reported."
    return headers, [["NOT TESTED", "—", "—", "—"]], "No per-model inference evidence is available for this burst yet."


class R1View(QWidget):
    """R1 — Live Signal Triage tab."""

    refresh_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("MentorPage")
        self._r1: Dict[str, Any] = {}
        self._book: Dict[str, Any] = {}
        self._results: Dict[str, Dict[str, Any]] = {}
        self._options: List[Dict[str, Any]] = []
        self._selected_option: Optional[Dict[str, Any]] = None
        self._display_source: Optional[Dict[str, Any]] = None
        self._selected_burst_index: int = 0
        self._queue_row_burst: List[Optional[int]] = []
        self._worker: Optional[R1ReplayWorker] = None
        self._last_request: Optional[Dict[str, Any]] = None
        self._run_started_at: float = 0.0
        self._state: str = "IDLE"
        self._cleared: bool = False
        self._live_probe: Dict[str, Any] = {}
        self._live_hint: Dict[str, Any] = discover_live_sdr_hint()
        self._syncing = False
        self._waveform_png: Optional[str] = None
        self._build_ui()

    # ================================================================== UI
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.scroll, self.page, self.layout = scroll_page()
        outer.addWidget(self.scroll)

        # ---- Header / requirement strip ----
        head = Card("R1 — LIVE SIGNAL TRIAGE", "Streaming burst detection → processing queue → per-burst AI/DSP triage → ≤10 s latency")
        strip = QHBoxLayout()
        strip.setSpacing(8)
        strip.addWidget(QLabel("R1 CHECKLIST:"))
        self.req_badges: Dict[str, StatusBadge] = {}
        for rid in ("R1.1", "R1.2", "R1.3", "R1.4"):
            lbl = QLabel(rid)
            lbl.setStyleSheet(f"color: {T.TEXT_SECONDARY}; font-weight: 800; font-size: 11px;")
            strip.addWidget(lbl)
            badge = StatusBadge("NOT TESTED")
            badge.setMinimumWidth(112)
            self.req_badges[rid] = badge
            strip.addWidget(badge)
            strip.addSpacing(6)
        strip.addStretch(1)
        self.btn_reload_artifact = make_button("RELOAD R1 ARTIFACT", "GhostBtn")
        self.btn_reload_artifact.setToolTip("Re-read outputs/mentor_demo/r1_measurements.json and refresh derived statuses")
        self.btn_reload_artifact.clicked.connect(self.refresh_requested.emit)
        strip.addWidget(self.btn_reload_artifact)
        head.add_layout(strip)
        self.req_note = QLabel("Status source: —")
        self.req_note.setObjectName("Muted")
        self.req_note.setWordWrap(True)
        head.add_widget(self.req_note)
        self.live_banner = Banner("Live reception status: —", kind="info")
        head.add_widget(self.live_banner)
        self.run_banner = Banner(
            "No R1 replay has been run in this session. Loaded artifact results are shown when available; press START / REPLAY to execute the real engine.",
            kind="info",
        )
        head.add_widget(self.run_banner)
        self.synth_banner = Banner(
            "SYNTHETIC TEST CAPTURE selected — this is NOT real OTA and is excluded from R1.4 / Transmission A-B-C evidence.",
            kind="warn",
        )
        self.synth_banner.setVisible(False)
        head.add_widget(self.synth_banner)
        self.layout.addWidget(head)

        # ---- Acquisition & controls ----
        self.acq_card = Card("ACQUISITION & CONTROLS", "Source selector, capture inventory, real-time streaming state and waveform")
        controls = QHBoxLayout()
        controls.setSpacing(8)
        lbl_type = QLabel("SOURCE TYPE")
        lbl_type.setStyleSheet(f"color: {T.TEXT_MUTED}; font-size: 10px; font-weight: 800; letter-spacing: 1px;")
        controls.addWidget(lbl_type)
        self.category_combo = QComboBox()
        for label, _val in R1_SOURCE_TYPE_OPTIONS:
            self.category_combo.addItem(label, _val)
        self.category_combo.setMinimumWidth(190)
        self.category_combo.currentIndexChanged.connect(self._on_category_changed)
        controls.addWidget(self.category_combo)

        lbl_cap = QLabel("CAPTURE")
        lbl_cap.setStyleSheet(f"color: {T.TEXT_MUTED}; font-size: 10px; font-weight: 800; letter-spacing: 1px;")
        controls.addWidget(lbl_cap)
        self.capture_combo = QComboBox()
        self.capture_combo.setMinimumWidth(280)
        self.capture_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.capture_combo.currentIndexChanged.connect(self._on_capture_changed)
        controls.addWidget(self.capture_combo, 1)

        self.btn_select = make_button("SELECT CAPTURE", "GhostBtn")
        self.btn_select.setToolTip("Re-scan capture inventory and select the highlighted capture")
        self.btn_select.clicked.connect(self._on_select_capture)
        controls.addWidget(self.btn_select)
        self.btn_browse = make_button("BROWSE…", "GhostBtn")
        self.btn_browse.setToolTip("Add a local IQ / WAV / SigMF file as a capture")
        self.btn_browse.clicked.connect(self._on_browse)
        controls.addWidget(self.btn_browse)
        self.acq_card.add_layout(controls)

        controls2 = QHBoxLayout()
        controls2.setSpacing(8)
        self.btn_start = make_button("START / REPLAY", "RunBtn")
        self.btn_start.setToolTip("Run the selected source through the real R1 streaming triage engine in a background thread")
        self.btn_start.clicked.connect(self._on_start)
        controls2.addWidget(self.btn_start)
        self.btn_stop = make_button("STOP", "DangerBtn")
        self.btn_stop.setToolTip("Cancel the running replay")
        self.btn_stop.clicked.connect(self._on_stop)
        controls2.addWidget(self.btn_stop)
        self.btn_replay = make_button("REPLAY", "GhostBtn")
        self.btn_replay.setToolTip("Repeat the last R1 replay (or run the selected capture)")
        self.btn_replay.clicked.connect(self._on_replay)
        controls2.addWidget(self.btn_replay)
        self.btn_clear = make_button("CLEAR ANALYSIS", "GhostBtn")
        self.btn_clear.setToolTip("Clear the displayed analysis panels (source selection and artifacts remain)")
        self.btn_clear.clicked.connect(self._on_clear)
        controls2.addWidget(self.btn_clear)
        controls2.addSpacing(8)
        self.state_badge = QLabel("IDLE")
        self.state_badge.setStyleSheet(_state_badge_style("IDLE"))
        controls2.addWidget(self.state_badge)
        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        self.progress.setFixedWidth(190)
        self.progress.setFormat("IDLE")
        controls2.addWidget(self.progress)
        controls2.addStretch(1)
        self.acq_card.add_layout(controls2)

        self.streaming_label = QLabel("Streaming state: IDLE")
        self.streaming_label.setStyleSheet(f"color: {T.TEXT_SECONDARY}; font-size: 11px;")
        self.streaming_label.setWordWrap(True)
        self.acq_card.add_widget(self.streaming_label)

        self.acq_grid = KeyValueGrid([], columns=3)
        self.acq_card.add_widget(self.acq_grid)

        self.acq_wave_stack = QStackedWidget()
        self.acq_waveform = WaveformChart("ACQUISITION WAVEFORM — captured signal preview", "Burst regions overlaid; selected burst highlighted", height=250)
        self.acq_wave_stack.addWidget(self.acq_waveform)
        self.acq_wave_image = QLabel()
        self.acq_wave_image.setAlignment(Qt.AlignCenter)
        self.acq_wave_image.setStyleSheet(f"color: {T.TEXT_MUTED}; background-color: #0b1018; border: 1px solid {T.BORDER}; border-radius: 6px; padding: 6px;")
        self.acq_wave_image.setMinimumHeight(250)
        self.acq_wave_stack.addWidget(self.acq_wave_image)
        self.acq_card.add_widget(self.acq_wave_stack)
        self.acq_wave_note = QLabel("")
        self.acq_wave_note.setObjectName("Muted")
        self.acq_wave_note.setWordWrap(True)
        self.acq_card.add_widget(self.acq_wave_note)
        self.layout.addWidget(self.acq_card)

        # ---- Burst detection ----
        self.burst_card = Card("BURST DETECTION — RAW WAVEFORM, POWER vs TIME, QUEUE", "Automatic detection (no manual cropping) · noise floor / threshold overlays · live processing queue")
        self.detection_label = QLabel("NOT TESTED — no R1 analysis loaded or replayed yet")
        self.detection_label.setWordWrap(True)
        self.detection_label.setStyleSheet(f"color: {T.TEXT}; font-size: 11px; font-weight: 700;")
        self.burst_card.add_widget(self.detection_label)
        self.selected_region_label = QLabel("Selected signal region: —")
        self.selected_region_label.setWordWrap(True)
        self.selected_region_label.setStyleSheet(f"color: {T.CYAN}; font-size: 11px;")
        self.burst_card.add_widget(self.selected_region_label)

        charts_row = QHBoxLayout()
        charts_row.setSpacing(10)
        self.detect_waveform = WaveformChart("RAW WAVEFORM — detected bursts", "Click a queue row to highlight its signal region", height=280)
        self.power_chart = PowerChart("POWER vs TIME — detector view", "Noise floor & threshold overlays", height=280)
        charts_row.addWidget(self.detect_waveform, 1)
        charts_row.addWidget(self.power_chart, 1)
        self.burst_card.add_layout(charts_row)

        self.queue_table = QTableWidget(0, 10)
        self.queue_table.setHorizontalHeaderLabels(
            ["Burst ID", "Capture ID", "Start (ms)", "End (ms)", "Duration (ms)", "Samples", "Queue Entry (UTC)", "Status", "Latency", "Within 10 s"]
        )
        self.queue_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.queue_table.setSelectionBehavior(QTableWidget.SelectRows)
        self.queue_table.setSelectionMode(QTableWidget.SingleSelection)
        self.queue_table.setAlternatingRowColors(True)
        self.queue_table.verticalHeader().setVisible(False)
        self.queue_table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.queue_table.itemSelectionChanged.connect(self._on_queue_selection)
        self.queue_table.setMinimumHeight(80)
        self.burst_card.add_widget(self.queue_table)
        self.queue_empty_label = QLabel("No processing-queue rows yet — run an R1 replay or load the artifact.")
        self.queue_empty_label.setObjectName("Muted")
        self.burst_card.add_widget(self.queue_empty_label)
        self.layout.addWidget(self.burst_card)

        # ---- Triage + model evidence ----
        triage_row = QHBoxLayout()
        triage_row.setSpacing(10)
        self.triage_card = Card("BURST TRIAGE — SELECTED BURST", "Modulation · confidence · baud · CFO · SNR · bandwidth · duration · latency · status")
        self.triage_badge = StatusBadge("NOT TESTED")
        self.triage_card.set_title("BURST TRIAGE — SELECTED BURST", "Modulation · confidence · baud · CFO · SNR · bandwidth · duration · latency · status", right_widget=self.triage_badge)
        self.triage_grid = KeyValueGrid([], columns=2)
        self.triage_card.add_widget(self.triage_grid)
        self.triage_note = QLabel("No burst selected.")
        self.triage_note.setObjectName("Muted")
        self.triage_note.setWordWrap(True)
        self.triage_card.add_widget(self.triage_note)
        triage_row.addWidget(self.triage_card, 5)

        self.model_card = Card("INDIVIDUAL MODEL EVIDENCE", "Modulation | 1D ResNet | 2D CNN | Fusion — real per-model inference")
        self.model_table = QTableWidget(0, 4)
        self.model_table.setHorizontalHeaderLabels(["Modulation", "1D ResNet", "2D CNN", "Fusion"])
        self.model_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.model_table.verticalHeader().setVisible(False)
        self.model_table.setAlternatingRowColors(True)
        self.model_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.model_table.setMinimumHeight(90)
        self.model_card.add_widget(self.model_table)
        self.model_note = QLabel("No model evidence.")
        self.model_note.setObjectName("Muted")
        self.model_note.setWordWrap(True)
        self.model_card.add_widget(self.model_note)
        triage_row.addWidget(self.model_card, 6)
        self.layout.addLayout(triage_row)

        # ---- Symbol rate + latency ----
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(10)
        self.sr_card = Card("SYMBOL-RATE CANDIDATES & XGBOOST EVIDENCE", "Ranked candidates from the symbol-rate ranker with DSP support evidence")
        self.sr_table = QTableWidget(0, 5)
        self.sr_table.setHorizontalHeaderLabels(["Rank", "Candidate rate", "XGBoost score", "Samples / symbol", "Supported by"])
        self.sr_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.sr_table.verticalHeader().setVisible(False)
        self.sr_table.setAlternatingRowColors(True)
        self.sr_table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.sr_table.setMinimumHeight(100)
        self.sr_card.add_widget(self.sr_table)
        self.xgb_grid = KeyValueGrid([], columns=2)
        self.sr_card.add_widget(self.xgb_grid)
        self.sr_note = QLabel("No symbol-rate evidence.")
        self.sr_note.setObjectName("Muted")
        self.sr_note.setWordWrap(True)
        self.sr_card.add_widget(self.sr_note)
        bottom_row.addWidget(self.sr_card, 5)

        self.latency_card = Card("LATENCY — CAPTURE COMPLETION → TRIAGE", "Target ≤ 10 s queue-inclusive; measured from real timestamps")
        self.latency_badge = StatusBadge("NOT TESTED")
        self.latency_card.set_title("LATENCY — CAPTURE COMPLETION → TRIAGE", "Target ≤ 10 s queue-inclusive; measured from real timestamps", right_widget=self.latency_badge)
        tiles = QHBoxLayout()
        tiles.setSpacing(8)
        self.lat_avg = StatTile("AVG LATENCY", "—", "capture completion → triage", accent=T.CYAN)
        self.lat_median = StatTile("MEDIAN", "—", "queue-inclusive", accent=T.CYAN)
        self.lat_max = StatTile("MAX", "—", "worst burst", accent=T.AMBER)
        for t in (self.lat_avg, self.lat_median, self.lat_max):
            tiles.addWidget(t)
        self.latency_card.add_layout(tiles)
        self.latency_grid = KeyValueGrid([], columns=2)
        self.latency_card.add_widget(self.latency_grid)
        self.latency_breakdown = QTableWidget(0, 5)
        self.latency_breakdown.setHorizontalHeaderLabels(["Timing stage", "Mean", "Median", "Max", "Count"])
        self.latency_breakdown.setEditTriggers(QTableWidget.NoEditTriggers)
        self.latency_breakdown.verticalHeader().setVisible(False)
        self.latency_breakdown.setAlternatingRowColors(True)
        self.latency_breakdown.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.latency_breakdown.setMinimumHeight(100)
        self.latency_card.add_widget(self.latency_breakdown)
        self.latency_note = QLabel("No latency measurements.")
        self.latency_note.setObjectName("Muted")
        self.latency_note.setWordWrap(True)
        self.latency_card.add_widget(self.latency_note)
        bottom_row.addWidget(self.latency_card, 6)
        self.layout.addLayout(bottom_row)

        # ---- Transmission A/B/C ----
        self.trans_card = Card("THREE DISTINCT REAL TRANSMISSIONS — A / B / C", "Recorded OTA replay is clearly distinguished from live RF; each card carries provenance and working Replay / Analyze actions")
        self.r14_badge = StatusBadge("NOT TESTED")
        self.r14_note = QLabel("R1.4 status: —")
        self.r14_note.setWordWrap(True)
        self.r14_note.setStyleSheet(f"color: {T.TEXT_SECONDARY}; font-size: 11px;")
        row14 = QHBoxLayout()
        row14.setSpacing(8)
        row14.addWidget(self.r14_badge)
        row14.addWidget(self.r14_note, 1)
        self.trans_card.add_layout(row14)
        self.cards_container = QWidget()
        self.cards_layout = QHBoxLayout(self.cards_container)
        self.cards_layout.setContentsMargins(0, 0, 0, 0)
        self.cards_layout.setSpacing(10)
        self.trans_card.add_widget(self.cards_container)
        self.comparison_table = QTableWidget(0, 7)
        self.comparison_table.setHorizontalHeaderLabels(["Source", "Bursts", "Modulation", "Baud", "CFO", "SNR", "Latency"])
        self.comparison_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.comparison_table.verticalHeader().setVisible(False)
        self.comparison_table.setAlternatingRowColors(True)
        self.comparison_table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.comparison_table.setMinimumHeight(120)
        self.trans_card.add_widget(self.comparison_table)
        self.transmission_cards: Dict[str, Dict[str, Any]] = {}
        self.layout.addWidget(self.trans_card)

        # ---- Live RF evidence (genuine live reception; remote network SDR) ----
        self.live_card = Card(
            "LIVE RF CAPTURES — GENUINE LIVE RECEPTION (REMOTE KIWISDR)",
            "Three distinct live RF transmissions received in real time; remote public KiwiSDR, receive-only; NOT local RTL-SDR and NOT recorded OTA replay",
        )
        self.live_note = QLabel("No genuine live RF capture is present in the loaded artifact.")
        self.live_note.setWordWrap(True)
        self.live_note.setObjectName("Muted")
        self.live_note.setStyleSheet(f"color: {T.TEXT_SECONDARY}; font-size: 11px;")
        self.live_card.add_widget(self.live_note)
        self.live_table = QTableWidget(0, 12)
        self.live_table.setHorizontalHeaderLabels([
            "Slot", "Live source", "Frequency", "Host", "IQ samples", "Bursts",
            "Modulation", "Baud", "CFO", "SNR", "Latency", "Evidence",
        ])
        self.live_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.live_table.verticalHeader().setVisible(False)
        self.live_table.setAlternatingRowColors(True)
        self.live_table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.live_table.setMinimumHeight(140)
        self.live_card.add_widget(self.live_table)
        self.live_buttons = QHBoxLayout()
        self.live_buttons.setSpacing(8)
        self.live_buttons.addStretch(1)
        self.btn_open_live_json = make_button("OPEN LIVE EVIDENCE (JSON)", "GhostBtn")
        self.btn_open_live_json.clicked.connect(lambda: self._open_artifact(artifact_paths()["r1"]))
        self.live_buttons.addWidget(self.btn_open_live_json)
        self.btn_open_live_wave = make_button("OPEN WAVEFORM PNG", "GhostBtn")
        self.btn_open_live_wave.clicked.connect(self._open_waveform_png)
        self.live_buttons.addWidget(self.btn_open_live_wave)
        self.live_card.add_layout(self.live_buttons)
        self.layout.addWidget(self.live_card)

        # ---- Provenance ----
        self.prov_card = Card("R1 ARTIFACT & PROVENANCE", "Artifact path, live-reception probe, synthetic separation and limitations")
        self.prov_grid = KeyValueGrid([], columns=2)
        self.prov_card.add_widget(self.prov_grid)
        self.prov_buttons = QHBoxLayout()
        self.prov_buttons.setSpacing(8)
        self.prov_buttons.addStretch(1)
        self.btn_open_r1 = make_button("OPEN R1 ARTIFACT", "GhostBtn")
        self.btn_open_r1.clicked.connect(lambda: self._open_artifact(artifact_paths()["r1"]))
        self.prov_buttons.addWidget(self.btn_open_r1)
        self.btn_open_wave_png = make_button("OPEN WAVEFORM PNG", "GhostBtn")
        self.btn_open_wave_png.clicked.connect(self._open_waveform_png)
        self.prov_buttons.addWidget(self.btn_open_wave_png)
        self.btn_open_r1_folder = make_button("OPEN FOLDER", "GhostBtn")
        self.btn_open_r1_folder.clicked.connect(lambda: open_folder_for(artifact_paths()["dir"], self))
        self.prov_buttons.addWidget(self.btn_open_r1_folder)
        self.prov_card.add_layout(self.prov_buttons)
        self.layout.addWidget(self.prov_card)
        self.layout.addStretch(1)

        self._update_controls()

    # ================================================================ data
    def set_data(self, book: Dict[str, Any], r1: Optional[Dict[str, Any]] = None) -> None:
        self._book = book or {}
        self._r1 = r1 if r1 is not None else load_r1()
        self._waveform_png = self._r1.get("waveform_png")
        # Drop stale overrides that no longer match a newer artifact? Keep session run results
        # only for sources whose artifact timestamp changed is overkill; results are real runs, so keep them.
        self.req_note.setText(
            "Status source: outputs/mentor_demo/requirements.json (authoritative; R1.4 clamped to honest PARTIAL unless live RF is established)."
            if self._book.get("source") == "requirements.json"
            else "requirements.json not generated yet — R1 statuses below are derived conservatively from the measured R1 artifact data (never fabricated)."
        )
        self._populate_live_banner()
        self._render_req_strip()
        # default category: RECORDED OTA REPLAY
        self._syncing = True
        idx = self.category_combo.findData("RECORDED OTA REPLAY")
        if idx >= 0:
            self.category_combo.setCurrentIndex(idx)
        self._syncing = False
        self._populate_captures(prefer_slot="A")
        self._render_cards()
        self._render_provenance()
        self._update_controls()

    def _effective_r1(self) -> Dict[str, Any]:
        """Artifact state overlaid with real replay results from this session."""
        base = dict(self._r1 or {})
        if not self._results:
            return base
        real = []
        # artifact sources replaced by session results where ids match
        for src in base.get("real_sources", []) or []:
            real.append(self._results.get(src.get("source_id"), src))
        # new real results not in artifact
        known = {s.get("source_id") for s in real}
        discovered = self._discovered_ota_sources()
        for src in self._results.values():
            if src.get("is_synthetic"):
                continue
            if src.get("source_id") in known:
                continue
            # only include if it corresponds to a known OTA source or is a live/recorded real source
            if not src.get("is_real_ota") and not src.get("is_live"):
                continue
            real.append(src)
            known.add(src.get("source_id"))
        # fall back to discovered OTA sources for slots not covered
        if len(real) < 3 and discovered:
            used = {str(s.get("source_id")) for s in real}
            for ds in discovered:
                if len(real) >= 3:
                    break
                if str(ds.get("source_id")) in used:
                    continue
                real.append(ds)
        bursts = [b for s in real for b in s.get("bursts", [])]
        eff = dict(base)
        eff["present"] = bool(base.get("present") or any(s.get("bursts") for s in real))
        eff["real_sources"] = real
        eff["sources"] = real
        eff["bursts"] = bursts
        if bursts:
            from .loaders import _normalize_latency_from_stats

            eff["latency"] = _normalize_latency_from_stats(None, bursts)
        else:
            eff["latency"] = base.get("latency")
        return eff

    def _statuses(self) -> Dict[str, str]:
        return r1_display_statuses(self._effective_r1(), self._book)

    def _render_req_strip(self) -> None:
        statuses = self._statuses()
        for rid, badge in self.req_badges.items():
            badge.set_status(statuses.get(rid, "NOT TESTED"))
        r14 = statuses.get("R1.4", "NOT TESTED")
        live_ok = bool((self._effective_r1() or {}).get("live_established"))
        self.r14_badge.set_status(r14)
        real = self._effective_r1().get("real_sources", [])
        live_srcs = self._effective_r1().get("live_sources", []) or []
        if live_ok:
            freq_txt = ", ".join(
                f"{(s.get('provenance') or {}).get('kiwi_freq_khz') or ((s.get('input') or {}).get('center_freq_hz') or 0) / 1000:g} kHz"
                for s in live_srcs
            )
            self.r14_note.setText(
                f"R1.4 status {r14}: live RF reception established — {len(live_srcs)} distinct live RF transmission(s) "
                + (f"({freq_txt}) " if freq_txt else "")
                + f"from remote public KiwiSDR (receive-only; NOT local RTL-SDR), plus {len(real)} distinct recorded OTA replays A/B/C. "
                "Recorded replays are not counted as live RF."
            )
        else:
            self.r14_note.setText(
                f"R1.4 honest status {r14}: {len(real)} distinct real transmission(s) processed by recorded OTA replay; "
                "live RF reception is NOT established (recorded replay is not live RF), so VERIFIED is not claimed."
            )

    def _populate_live_banner(self) -> None:
        r1 = self._effective_r1()
        live = r1.get("live_reception", {}) or {}
        established = bool(r1.get("live_established"))
        if established:
            live_srcs = r1.get("live_sources", []) or []
            freqs = []
            host = ""
            for s in live_srcs:
                p = s.get("provenance") or {}
                f = p.get("kiwi_freq_khz")
                if f is None and (s.get("input") or {}).get("center_freq_hz"):
                    f = float((s.get("input") or {})["center_freq_hz"]) / 1000.0
                if f is not None:
                    freqs.append(f"{float(f):g} kHz")
                host = host or p.get("kiwi_host") or ""
            self.live_banner.set_kind("ok")
            self.live_banner.set_text(
                "LIVE RF RECEPTION ESTABLISHED — "
                + (f"{len(live_srcs)} distinct live RF transmission(s) at {', '.join(freqs)} " if live_srcs else "")
                + (f"from remote public KiwiSDR {host} (receive-only; NOT local RTL-SDR). " if host else "")
                + "Recorded A/B/C transmissions are replay and are NOT live RF. See LIVE RF CAPTURES below."
            )
        elif r1.get("present"):
            self.live_banner.set_kind("warn")
            self.live_banner.set_text(
                "LIVE vs RECORDED: No live RF reception established. All three real transmissions were replayed from declared OTA recordings "
                "(not live RF). RTL-SDR probe: "
                + self._probe_text(live.get("rtl_sdr"))
                + " · KiwiSDR probe: "
                + self._probe_text(live.get("kiwisdr"))
                + ". Recorded OTA replay is clearly labelled RECORDED OTA REPLAY; LIVE SDR remains selectable but reports hardware unavailability honestly."
            )
        else:
            hint = self._live_hint or {}
            self.live_banner.set_kind("info")
            self.live_banner.set_text(
                "LIVE vs RECORDED: r1_measurements.json is not loaded yet. RTL-SDR hardware verified: "
                + str(bool(hint.get("hardware_verified")))
                + ". Select RECORDED OTA REPLAY and press START / REPLAY to run the real engine; LIVE SDR will report availability honestly."
            )

    @staticmethod
    def _probe_text(val: Any) -> str:
        if val is None:
            return "not probed"
        if isinstance(val, dict):
            if val.get("error"):
                return f"error: {val.get('error')}"
            if val.get("available") is False or val.get("status") in {"UNAVAILABLE", "NOT_AVAILABLE", "ABSENT"}:
                return "unavailable"
            if val.get("available") is True or val.get("status") in {"AVAILABLE", "OK"}:
                return "available"
            return " · ".join(f"{k}={v}" for k, v in list(val.items())[:4] if not isinstance(v, (dict, list)))
        return str(val)

    def _discovered_ota_sources(self) -> List[Dict[str, Any]]:
        out = []
        for c in discover_ota_captures():
            if not c.get("path"):
                continue
            out.append({
                "source_id": c.get("source_id"),
                "slot": c.get("slot"),
                "label": c.get("label") or c.get("source_id"),
                "classification": "RECORDED OTA REPLAY",
                "source_type": "RECORDED OTA REPLAY",
                "is_live": False,
                "is_synthetic": False,
                "is_real_ota": True,
                "is_complete": False,
                "status_state": "NOT ANALYZED",
                "provenance": c.get("provenance", {}),
                "input": {
                    "file": c.get("path"),
                    "sample_rate_hz": c.get("sample_rate_hz"),
                    "center_freq_hz": c.get("center_freq_hz"),
                    "duration_s": c.get("duration_s"),
                    "samples": c.get("samples"),
                },
                "waveform": None,
                "power": None,
                "bursts": [],
                "queue_rows": [],
                "burst_regions": [],
                "latency": None,
                "summary": {},
                "origin": "discovered",
            })
        return out

    # ======================================================== selection flow
    @property
    def _category(self) -> str:
        return str(self.category_combo.currentData() or self.category_combo.currentText() or "RECORDED OTA REPLAY").upper()

    def _on_category_changed(self, *_args) -> None:
        if self._syncing:
            return
        self._cleared = False
        self._populate_captures(prefer_slot=None)
        self._render_selected()
        self._update_controls()

    def _source_list_for_current(self) -> List[Dict[str, Any]]:
        return r1_options_for_category(self._category, self._r1)

    def _populate_captures(self, prefer_slot: Optional[str] = None) -> None:
        self._syncing = True
        self.capture_combo.blockSignals(True)
        self.capture_combo.clear()
        self._syncing = False
        self.capture_combo.blockSignals(False)
        cat = self._category
        if "LIVE" in cat:
            live_opts = self._source_list_for_current()
            if live_opts:
                self._options = live_opts
                for opt in live_opts:
                    tag = f"[{opt.get('slot')}] " if opt.get("slot") else ""
                    self.capture_combo.addItem(tag + str(opt.get("label") or opt.get("source_id")), opt)
                pick = 0
                if prefer_slot:
                    for i, opt in enumerate(live_opts):
                        if str(opt.get("slot") or "").upper() == str(prefer_slot).upper():
                            pick = i
                            break
                self.capture_combo.setCurrentIndex(pick)
                self._selected_option = live_opts[pick]
                self.capture_combo.setEnabled(True)
                self.btn_browse.setEnabled(False)
                self.btn_select.setEnabled(False)
                self._syncing = False
                self._render_selected()
                self._update_controls()
                return
            # No live artifact evidence yet: allow a new live receiver capture.
            self._options = []
            self._selected_option = None
            self.capture_combo.addItem("LIVE SDR receiver — no file capture (uses attached SDR / KiwiSDR)")
            self.capture_combo.setEnabled(False)
            self.btn_browse.setEnabled(False)
            self.btn_select.setEnabled(False)
            self._syncing = False
            self._render_selected()
            self._update_controls()
            return
        self.capture_combo.setEnabled(True)
        self.btn_browse.setEnabled(cat in {"IQ FILE", "WAV FILE", "SIGMF CAPTURE"})
        self.btn_select.setEnabled(True)
        self._options = self._source_list_for_current()
        if not self._options:
            self.capture_combo.addItem("No captures found for this source type")
            self._selected_option = None
        else:
            for opt in self._options:
                tag = ""
                if opt.get("slot") and not opt.get("is_synthetic"):
                    tag = f"[{opt.get('slot')}] "
                elif opt.get("is_synthetic"):
                    tag = "[SYNTHETIC TEST CAPTURE] "
                self.capture_combo.addItem(tag + str(opt.get("label") or opt.get("source_id")), opt)
            pick = 0
            if prefer_slot:
                for i, opt in enumerate(self._options):
                    if str(opt.get("slot") or "").upper() == str(prefer_slot).upper():
                        pick = i
                        break
            self.capture_combo.setCurrentIndex(pick)
            self._selected_option = self._options[pick]
        self._syncing = False

    def _on_capture_changed(self, idx: int) -> None:
        if self._syncing or idx < 0:
            return
        opt = self.capture_combo.itemData(idx)
        self._selected_option = opt if isinstance(opt, dict) else None
        self._cleared = False
        self._render_selected()
        self._update_controls()

    def _on_select_capture(self) -> None:
        if "LIVE" in self._category:
            return
        self._cleared = False
        current = self._selected_option.get("source_id") if isinstance(self._selected_option, dict) else None
        self._populate_captures(prefer_slot=None)
        if current:
            for i in range(self.capture_combo.count()):
                data = self.capture_combo.itemData(i)
                if isinstance(data, dict) and str(data.get("source_id")) == str(current):
                    self.capture_combo.setCurrentIndex(i)
                    break
        count = len(self._options)
        self.run_banner.set_kind("info")
        self.run_banner.set_text(
            f"Capture inventory re-scanned: {count} capture(s) available for {self._category}. "
            + ("Selected the highlighted capture." if count else "No matching captures on disk yet.")
        )
        self._render_selected()
        self._update_controls()

    def _on_browse(self) -> None:
        cat = self._category
        filters = {
            "IQ FILE": "IQ files (*.iq *.bin *.cf32 *.cs16 *.cu8 *.npy);;All Files (*.*)",
            "WAV FILE": "WAV audio (*.wav);;All Files (*.*)",
            "SIGMF CAPTURE": "SigMF (*.sigmf-data *.sigmf-meta);;All Files (*.*)",
        }
        fpath, _ = QFileDialog.getOpenFileName(self, f"Select {cat} capture", str(Path.cwd()), filters.get(cat, "All Files (*.*)"))
        if not fpath:
            return
        p = Path(fpath)
        is_synth = any(part in {"full_verification_suite", "test_signals"} for part in p.parts)
        opt = {
            "source_id": p.stem,
            "label": p.name + (" [SYNTHETIC TEST CAPTURE]" if is_synth else ""),
            "path": str(p),
            "slot": None,
            "classification": "SYNTHETIC TEST CAPTURE" if is_synth else "RECORDED OTA REPLAY",
            "source_type": cat,
            "is_synthetic": is_synth,
            "is_real_ota": not is_synth,
            "is_live": False,
            "metadata": {},
            "provenance": {},
            "origin": "browse",
        }
        self._options.append(opt)
        self._syncing = True
        self.capture_combo.addItem(opt["label"], opt)
        self.capture_combo.setCurrentIndex(self.capture_combo.count() - 1)
        self._syncing = False
        self._selected_option = opt
        self._cleared = False
        self.run_banner.set_kind("info")
        self.run_banner.set_text(f"Added local capture {p.name} ({cat}). Press START / REPLAY to run it through the real engine.")
        self._render_selected()
        self._update_controls()

    # ============================================================== controls
    def _request_for_option(self, opt: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        cat = self._category
        if "LIVE" in cat:
            opt_src = (opt or {}).get("source") if isinstance(opt, dict) else None
            if isinstance(opt_src, dict) and opt.get("is_live"):
                prov = opt.get("provenance") or opt_src.get("provenance") or {}
                ev = opt_src.get("live_evidence") or {}
                inp = opt_src.get("input") or {}
                freq_khz = ev.get("freq_khz") or prov.get("kiwi_freq_khz")
                if freq_khz is None and inp.get("center_freq_hz") is not None:
                    freq_khz = float(inp["center_freq_hz"]) / 1000.0
                return {
                    "category": "LIVE SDR",
                    "source_id": opt.get("source_id") or opt_src.get("source_id") or "live_sdr",
                    "label": opt.get("label") or opt_src.get("label") or "LIVE SDR receiver",
                    "path": None,
                    "metadata": opt.get("metadata") or {},
                    "provenance": prov,
                    "is_real_ota": False,
                    "is_synthetic": False,
                    "kiwi_host": ev.get("host") or prov.get("kiwi_host"),
                    "kiwi_port": ev.get("port") or prov.get("kiwi_port"),
                    "kiwi_freq_khz": freq_khz,
                    "kiwi_use_tls": str(ev.get("scheme") or "ws").lower() == "wss",
                }
            return {
                "category": "LIVE SDR",
                "source_id": "live_sdr",
                "label": "LIVE SDR receiver",
                "path": None,
                "metadata": {},
                "provenance": {},
                "is_real_ota": False,
                "is_synthetic": False,
            }
        if not opt:
            return None
        is_synth = bool(opt.get("is_synthetic")) or "SYNTH" in str(opt.get("classification") or "").upper()
        return {
            "category": "SYNTHETIC TEST CAPTURE" if is_synth else ("LIVE SDR" if opt.get("is_live") else "RECORDED OTA REPLAY"),
            "ui_category": cat,
            "source_id": opt.get("source_id"),
            "label": opt.get("label"),
            "path": opt.get("path"),
            "slot": opt.get("slot"),
            "metadata": opt.get("metadata") or {},
            "provenance": opt.get("provenance") or {},
            "is_real_ota": bool(opt.get("is_real_ota")),
            "is_synthetic": is_synth,
        }

    def _start_request(self, request: Optional[Dict[str, Any]]) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        if request is None:
            return
        self._last_request = dict(request)
        self._run_started_at = time.time()
        self._worker = R1ReplayWorker(request, self)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.cancelled.connect(self._on_cancelled)
        self._set_state("PREPARING")
        self.run_banner.set_kind("info")
        self.run_banner.set_text(
            "R1 replay started in a background QThread — the real engine is being imported/loaded (heavy models lazy-load inside the worker)."
        )
        self.progress.setRange(0, 0)
        self.progress.setFormat("RUNNING")
        self._update_controls()
        self._worker.start()

    def _on_start(self) -> None:
        req = self._request_for_option(self._selected_option)
        if req is None:
            self.run_banner.set_kind("warn")
            self.run_banner.set_text("No capture is selected. Pick a source type and capture, or use BROWSE… to add a local file.")
            return
        self._start_request(req)

    def _on_replay(self) -> None:
        req = self._last_request if self._last_request else self._request_for_option(self._selected_option)
        if req is None:
            self.run_banner.set_kind("warn")
            self.run_banner.set_text("Nothing to replay yet — select a capture first.")
            return
        self._cleared = False
        self._start_request(req)

    def _on_stop(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._set_state("STOPPED")
            self.run_banner.set_kind("warn")
            self.run_banner.set_text("Stop requested — cancelling the R1 replay cooperatively (the worker raises from its progress callback)…")
            self._update_controls()

    def _on_clear(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
        self._cleared = True
        self._display_source = None
        self._selected_burst_index = 0
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("CLEARED")
        self._set_state("CLEARED")
        self._render_blank(self._selected_option, state="CLEARED")
        self._render_cards()
        self._render_latency(None)
        self._render_req_strip()
        self.run_banner.set_kind("info")
        self.run_banner.set_text("Analysis cleared. Source selection and artifact provenance remain; press START / REPLAY or select a capture to analyze again.")
        self._update_controls()

    def _set_state(self, state: str) -> None:
        self._state = state
        self.state_badge.setText(state)
        self.state_badge.setStyleSheet(_state_badge_style(state))
        if state not in {"STREAMING", "PREPARING", "LOADING MODELS", "FINALIZING", "RUNNING"}:
            self.streaming_label.setText(f"Streaming state: {state}")
            if state in {"COMPLETE", "ERROR", "UNAVAILABLE", "STOPPED", "CANCELLED", "CLEARED", "READY", "IDLE"}:
                self.progress.setRange(0, 100)
                ok = state in {"COMPLETE", "UNAVAILABLE", "READY"}
                self.progress.setValue(100 if ok else 0)
                self.progress.setFormat(state)

    def _update_controls(self) -> None:
        running = self._worker is not None and self._worker.isRunning()
        cat = self._category
        live = "LIVE" in cat
        has_selection = live or self._selected_option is not None
        self.btn_start.setEnabled((not running) and has_selection)
        self.btn_stop.setEnabled(running)
        self.btn_replay.setEnabled((not running) and (self._last_request is not None or has_selection))
        has_evidence = self._display_source is not None or (bool((self._r1 or {}).get("present")) and not bool(self._cleared))
        self.btn_clear.setEnabled(bool((not running) and has_evidence))
        self.btn_select.setEnabled((not running) and not live)
        self.btn_browse.setEnabled((not running) and cat in {"IQ FILE", "WAV FILE", "SIGMF CAPTURE"})
        self.category_combo.setEnabled(not running)
        self.capture_combo.setEnabled((not running) and not live)
        self.btn_reload_artifact.setEnabled(not running)

    # ============================================================== worker events
    def _on_progress(self, ev: Dict[str, Any]) -> None:
        if not isinstance(ev, dict) or self._cleared:
            return
        etype = str(ev.get("event") or "progress")
        if etype in {"phase", "prepare", "warmup"}:
            phase = str(ev.get("phase") or etype).upper()
            if "warm" in phase:
                self._set_state("LOADING MODELS")
            else:
                self._set_state("PREPARING")
            msg = str(ev.get("message") or f"Preparing ({phase.lower()})…")
            self.streaming_label.setText(f"Streaming state: {self._state} — {msg}")
            self.run_banner.set_text(msg)
            self.progress.setFormat(msg[:28] + ("…" if len(msg) > 28 else ""))
        elif etype == "live_probe":
            probe = ev.get("probe") or {}
            self._live_probe = probe if isinstance(probe, dict) else {}
            txt = self._probe_text(self._live_probe)
            self.streaming_label.setText(f"Streaming state: {self._state} — live SDR probe: {txt}")
        elif etype in {"source_start", "start"}:
            self._set_state("STREAMING")
            label = ev.get("label") or ev.get("source_id") or "capture"
            self.streaming_label.setText(f"Streaming state: STREAMING — feeding {label} through the real streaming pipeline (paced replay)…")
            self.run_banner.set_text(f"Streaming {label} through the R1 streaming pipeline…")
            self.progress.setFormat("STREAMING")
        elif etype == "chunk":
            self._set_state("STREAMING")
            chunks = ev.get("chunks_processed")
            bd = ev.get("bursts_detected")
            bt = ev.get("bursts_triaged")
            src = ev.get("source_id") or ""
            self.streaming_label.setText(
                f"Streaming state: STREAMING — {src} · chunks {chunks if chunks is not None else '—'} · "
                f"bursts detected {bd if bd is not None else '—'} · triaged {bt if bt is not None else '—'}"
            )
        elif etype in {"burst_detected", "burst_triaged"}:
            self._set_state("STREAMING")
            bid = ev.get("burst_id") or ""
            self.streaming_label.setText(
                f"Streaming state: STREAMING — {etype.replace('_', ' ')} {bid} · queues/triage continue in worker thread"
            )
        elif etype in {"source_done", "done"}:
            self._set_state("FINALIZING")
            self.streaming_label.setText("Streaming state: FINALIZING — assembling triage cards, queue rows and timing evidence…")
        elif etype in {"warning", "message"}:
            msg = str(ev.get("message") or "")
            if msg:
                self.streaming_label.setText(f"Streaming state: {self._state} — {msg}")

    def _on_finished(self, payload: Dict[str, Any]) -> None:
        self._worker = None
        elapsed = time.time() - self._run_started_at if self._run_started_at else None
        raw_src = payload.get("source") if isinstance(payload, dict) else None
        request = (payload.get("request") if isinstance(payload, dict) else None) or self._last_request or {}
        src = normalize_r1_source(raw_src, index=0, artifact=self._r1)
        if src is None:
            self._on_failed("R1 engine returned an unexpected result shape (no source dict).")
            return
        is_synth = bool(src.get("is_synthetic")) or "SYNTHETIC" in str(src.get("classification") or "").upper()
        src["is_synthetic"] = is_synth
        src["is_real_ota"] = (not is_synth) and src.get("classification") in {"RECORDED OTA REPLAY", "LIVE SDR"}
        sid = str(src.get("source_id") or request.get("source_id") or "capture")
        self._results[sid] = src
        # Ensure the replayed capture exists as an option in the current category
        self._syncing = True
        found_idx = -1
        new_opt = None
        for i, opt in enumerate(self._options):
            if str(opt.get("source_id")) == sid or (opt.get("path") and src.get("input", {}).get("file") and str(resolve_path(opt.get("path"))) == str(resolve_path(src.get("input", {}).get("file")))):
                found_idx = i
                break
        if found_idx < 0:
            new_opt = {
                "source_id": sid,
                "label": src.get("label") or sid,
                "path": src.get("input", {}).get("file"),
                "slot": src.get("slot") if src.get("slot") in {"A", "B", "C"} else None,
                "classification": src.get("classification"),
                "source_type": src.get("source_type") or self._category,
                "is_synthetic": is_synth,
                "is_real_ota": bool(src.get("is_real_ota")),
                "is_live": bool(src.get("is_live")),
                "metadata": {
                    "sample_rate_hz": src.get("input", {}).get("sample_rate_hz"),
                    "center_freq_hz": src.get("input", {}).get("center_freq_hz"),
                    "duration_s": src.get("input", {}).get("duration_s"),
                    "samples": src.get("input", {}).get("samples"),
                },
                "provenance": src.get("provenance") or {},
                "source": src,
                "origin": "engine_run",
            }
            if not is_synth and src.get("is_real_ota"):
                used = {str(o.get("source_id")) for o in self._options}
                for slot in ("A", "B", "C"):
                    if not any(str(o.get("slot")) == slot for o in self._options):
                        new_opt["slot"] = slot
                        break
                self._options.append(new_opt)
                self.capture_combo.addItem(new_opt["label"], new_opt)
                found_idx = self.capture_combo.count() - 1
            else:
                self._options.append(new_opt)
                self.capture_combo.addItem(("[SYNTHETIC TEST CAPTURE] " if is_synth else "") + str(new_opt["label"]), new_opt)
                found_idx = self.capture_combo.count() - 1
        else:
            # Update existing option's source & result
            self._options[found_idx]["source"] = src
        if found_idx >= 0:
            self.capture_combo.setCurrentIndex(found_idx)
            self._selected_option = self._options[found_idx]
        self._syncing = False
        self._cleared = False
        self._display_source = src
        self._selected_burst_index = 0
        # Render everything
        state = str(src.get("status_state") or "COMPLETE").upper()
        if state not in {"COMPLETE", "UNAVAILABLE", "ERROR"}:
            state = "COMPLETE" if src.get("bursts") else ("UNAVAILABLE" if str(src.get("source_kind")) == "live_sdr" else "COMPLETE")
        self._render_source(src, state_override=state)
        self._render_cards()
        self._render_req_strip()
        self._populate_live_banner()
        self._render_provenance()
        self._render_latency(self._overall_latency())
        self._update_controls()

        # Banner with truthful outcome
        n_b = len(src.get("bursts") or [])
        latency = (src.get("latency") or {}).get("avg_ms")
        mode_txt = "SYNTHETIC TEST CAPTURE (not real OTA)" if is_synth else str(src.get("classification") or "RECORDED OTA REPLAY")
        if state == "UNAVAILABLE":
            self._set_state("UNAVAILABLE")
            self.run_banner.set_kind("warn")
            self.run_banner.set_text(
                f"Source {sid} reported UNAVAILABLE: {src.get('status_message') or 'hardware/source unavailable'}. "
                "No live RF evidence was fabricated; see the live-reception probe above."
            )
        elif state == "ERROR":
            self._set_state("ERROR")
            self.run_banner.set_kind("error")
            self.run_banner.set_text(f"Engine returned ERROR for {sid}: {src.get('status_message') or 'see artifact/details'}.")
        else:
            self._set_state("COMPLETE")
            self.run_banner.set_kind("ok")
            self.run_banner.set_text(
                f"Real R1 engine run complete — {mode_txt} · {sid} · {n_b} burst(s) detected/triaged"
                + (f" · mean queue-inclusive latency {fmt_ms(latency)}" if latency is not None else "")
                + (f" · wall time {elapsed:.1f} s" if elapsed is not None else "")
                + ". Queue, per-model evidence, symbol-rate candidates and timings below are from this actual run."
            )

    def _on_failed(self, message: str) -> None:
        self._worker = None
        self._set_state("ERROR")
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("ERROR")
        self.run_banner.set_kind("error")
        short = str(message).split("\n\n")[0]
        self.run_banner.set_text(
            "R1 replay failed: " + short + "\nThe previous analysis (if any) remains displayed; no results were fabricated. "
            "Check phase2/mentor_demo/r1_engine.py and the error detail below."
        )
        self.run_banner.lbl.setToolTip(str(message))
        self.run_banner.setToolTip(str(message))
        self.streaming_label.setText(f"Streaming state: ERROR — {short}")
        self._update_controls()

    def _on_cancelled(self) -> None:
        self._worker = None
        self._set_state("CANCELLED")
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setFormat("STOPPED")
        self.run_banner.set_kind("warn")
        self.run_banner.set_text("R1 replay stopped by user. The displayed analysis (if any) is unchanged and no partial result was recorded as complete.")
        self._update_controls()

    def shutdown(self) -> None:
        """Cancels any in-flight replay so the QThread exits before window teardown."""
        worker = self._worker
        if worker is not None and worker.isRunning():
            try:
                worker.cancel()
                if not worker.wait(8000):
                    worker.terminate()
                    worker.wait(1500)
            except Exception:
                pass
        self._worker = None

    # ================================================================ render
    def _overall_latency(self) -> Optional[Dict[str, Any]]:
        if self._cleared:
            return None
        eff = self._effective_r1()
        if not eff or not eff.get("present"):
            return None
        latency = eff.get("latency")
        if isinstance(latency, dict) and latency.get("status") != "NOT TESTED":
            return latency
        return None

    def _current_source(self) -> Optional[Dict[str, Any]]:
        if self._cleared:
            return None
        opt = self._selected_option
        if isinstance(opt, dict):
            sid = str(opt.get("source_id") or "")
            if sid in self._results:
                return self._results[sid]
            if isinstance(opt.get("source"), dict) and not opt.get("source", {}).get("origin") == "discovered":
                return opt["source"]
            # discovered option may match an artifact source by path/source_id
            for src in self._r1.get("all_sources", []) or []:
                if str(src.get("source_id")) == sid:
                    return src
        return self._display_source if not self._cleared else None

    def _render_selected(self) -> None:
        if self._cleared:
            self._render_blank(self._selected_option, state="CLEARED")
            return
        if "LIVE" in self._category:
            live_src = self._current_source()
            if live_src is not None and (live_src.get("is_live") or live_src.get("bursts")):
                self._display_source = live_src
                state = str(live_src.get("status_state") or ("COMPLETE" if live_src.get("bursts") else "READY")).upper()
                if state not in {"COMPLETE", "UNAVAILABLE", "ERROR"}:
                    state = "COMPLETE" if live_src.get("bursts") else "READY"
                self._render_source(live_src, state_override=state)
                self._render_latency(self._overall_latency())
                self._update_controls()
                return
            self._render_blank(None, state="READY", live=True)
            return
        opt = self._selected_option
        if not opt:
            self._render_blank(None, state="READY")
            return
        src = self._current_source()
        if src is not None:
            self._display_source = src
            state = str(src.get("status_state") or ("COMPLETE" if src.get("bursts") else "READY")).upper()
            if state not in {"COMPLETE", "UNAVAILABLE", "ERROR"}:
                state = "READY"
            self._render_source(src, state_override=state)
        else:
            self._render_blank(opt, state="READY")
        self._render_latency(self._overall_latency())
        self._update_controls()

    def _render_blank(self, opt: Optional[Dict[str, Any]], state: str = "READY", live: bool = False) -> None:
        # Acquisition metadata from option or live hint
        self._display_source = None
        self.acq_waveform.set_data([], [])
        self.detect_waveform.set_data([], [])
        self.power_chart.set_power_data([], [], None, None)
        self._select_wave_image(False)
        self.acq_wave_note.setText("")
        self.queue_table.setRowCount(0)
        self.queue_empty_label.setVisible(True)
        self._queue_row_burst = []
        self.selected_region_label.setText("Selected signal region: —")
        self.detection_label.setText("NOT TESTED — no R1 analysis loaded or replayed for this capture yet")
        self.triage_grid.set_items([
            ("Modulation", "—"), ("Confidence", "—"), ("Symbol rate", "—"), ("CFO", "—"),
            ("SNR", "—"), ("Bandwidth", "—"), ("Duration", "—"), ("Latency", "—"),
            ("Status", "—"), ("Within 10 s target", "—"),
        ])
        self.triage_badge.set_status("NOT TESTED")
        self.triage_note.setText("No burst selected — run START / REPLAY to analyze the selected capture.")
        self.model_table.setRowCount(0)
        self.model_note.setText("No per-model inference evidence yet.")
        self.sr_table.setRowCount(0)
        self.xgb_grid.set_items([("XGBoost evidence", "—"), ("Best rate", "—")])
        self.sr_note.setText("No symbol-rate evidence yet.")
        self._render_latency(None)
        self._render_acq_fields(None, opt, live=live, state=state)
        if live:
            self.state_badge.setText(state)
            self.state_badge.setStyleSheet(_state_badge_style(state))
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
            self.progress.setFormat("READY")
            self.streaming_label.setText("Streaming state: READY — LIVE SDR selected; press START / REPLAY to probe/run the live source")
        else:
            self.state_badge.setText(state)
            self.state_badge.setStyleSheet(_state_badge_style(state))
            self.progress.setRange(0, 100)
            self.progress.setValue(0)
            self.progress.setFormat(state)
            self.streaming_label.setText("Streaming state: " + state + (" — capture selected; press START / REPLAY to analyze" if opt else " — select a capture"))
        self.synth_banner.setVisible(bool(opt and (opt.get("is_synthetic") or "SYNTH" in str(opt.get("classification") or "").upper())))

    def _render_acq_fields(self, src: Optional[Dict[str, Any]], opt: Optional[Dict[str, Any]] = None,
                           live: bool = False, state: str = "READY") -> None:
        if src is not None:
            inp = src.get("input", {}) or {}
            prov = src.get("provenance", {}) or {}
            streaming = src.get("streaming", {}) or {}
            cls = src.get("classification") or "—"
            ident = src.get("source_id") or inp.get("file") or "—"
            fs = inp.get("sample_rate_hz") or prov.get("sample_rate_hz")
            cfo = inp.get("center_freq_hz") or prov.get("center_freq_hz")
            n = inp.get("samples")
            dur = inp.get("duration_s")
            stream_state = state
            if streaming:
                extra = []
                if streaming.get("chunks_processed") is not None:
                    extra.append(f"{streaming.get('chunks_processed')} chunks")
                if streaming.get("paced_realtime") is not None:
                    extra.append("paced realtime" if streaming.get("paced_realtime") else "unpaced")
                if streaming.get("wall_duration_s") is not None:
                    extra.append(f"wall {fmt_s(streaming.get('wall_duration_s'))}")
                if extra:
                    stream_state = f"{state} · " + " · ".join(extra)
            wf = src.get("waveform") or {}
            wf_txt = (
                f"{len(wf.get('amplitude') or [])} preview samples"
                if wf.get("amplitude") else ("artifact image available" if self._waveform_png else "—")
            )
            items = [
                ("Source type", cls),
                ("Identifier", ident),
                ("Sample rate", fmt_rate(fs)),
                ("Center frequency", fmt_hz(cfo)),
                ("Samples", fmt_int(n)),
                ("Duration", fmt_s(dur)),
                ("Streaming state", stream_state),
                ("Waveform", wf_txt),
            ]
            self.acq_grid.set_items(items)
            badge_text = str(cls)
            self._set_state("COMPLETE" if state == "COMPLETE" else state)
        else:
            meta = (opt or {}).get("metadata") or {}
            cls = (opt or {}).get("classification") or ("LIVE SDR" if live else self._category)
            ident = (opt or {}).get("source_id") or ("live SDR receiver" if live else "—")
            items = [
                ("Source type", cls),
                ("Identifier", ident),
                ("Sample rate", fmt_rate(meta.get("sample_rate_hz")) if meta.get("sample_rate_hz") else "—"),
                ("Center frequency", fmt_hz(meta.get("center_freq_hz")) if meta.get("center_freq_hz") else "—"),
                ("Samples", fmt_int(meta.get("samples")) if meta.get("samples") else "—"),
                ("Duration", fmt_s(meta.get("duration_s")) if meta.get("duration_s") else "—"),
                ("Streaming state", f"{state} (not analyzed in this session)" if state != "READY" else "READY — not yet analyzed"),
                ("Waveform", "awaiting replay"),
            ]
            self.acq_grid.set_items(items)

    def _select_wave_image(self, use_image: bool) -> None:
        self.acq_wave_stack.setCurrentIndex(1 if use_image else 0)

    def _render_source(self, src: Dict[str, Any], state_override: Optional[str] = None) -> None:
        self._display_source = src
        state = (state_override or src.get("status_state") or "COMPLETE").upper()
        self._render_acq_fields(src, state=state)
        self._set_state(state if state in _STATE_COLORS else "COMPLETE")
        self.progress.setRange(0, 100)
        self.progress.setValue(100 if state in {"COMPLETE", "UNAVAILABLE"} else 0)
        self.progress.setFormat(state if state in {"COMPLETE", "UNAVAILABLE", "ERROR"} else "READY")
        is_synth = bool(src.get("is_synthetic")) or "SYNTHETIC" in str(src.get("classification") or "").upper()
        self.synth_banner.setVisible(is_synth)
        if state == "UNAVAILABLE":
            self.streaming_label.setText(
                f"Streaming state: UNAVAILABLE — {src.get('status_message') or 'source not available (honest hardware/source state)'}"
            )

        # Waveform / power
        def plot_source(selected: Optional[int]) -> None:
            wf = src.get("waveform") or {}
            pw = src.get("power") or {}
            bursts = src.get("bursts") or []
            regions = [{"burst_id": b.get("burst_id"), "start_s": b.get("start_s"), "end_s": b.get("end_s")} for b in bursts if b.get("start_s") is not None and b.get("end_s") is not None]
            times = wf.get("times_s") or []
            amp = wf.get("amplitude") or []
            if len(times) >= 2 and len(amp) >= 2:
                self.acq_waveform.set_data(times, amp, regions, selected)
                self.detect_waveform.set_data(times, amp, regions, selected)
                self._select_wave_image(False)
                self.acq_wave_note.setText(
                    f"Waveform preview: {len(amp):,} samples · {fmt_s(wf.get('duration_s')) if wf.get('duration_s') is not None else '—'} · "
                    + ("derived from real capture samples" if wf else "artifact preview")
                )
            else:
                self.acq_waveform.set_data([], [])
                self.detect_waveform.set_data([], [])
                if self._waveform_png:
                    rp = resolve_path(self._waveform_png)
                    if rp and rp.is_file():
                        pix = QPixmap(str(rp))
                        if not pix.isNull():
                            self.acq_wave_image.setPixmap(pix.scaledToWidth(1200, Qt.SmoothTransformation))
                            self._select_wave_image(True)
                            self.acq_wave_note.setText(f"No preview arrays in artifact — showing real waveform evidence image {relpath(rp)}.")
                        else:
                            self.acq_wave_note.setText("Waveform evidence image could not be decoded.")
                    else:
                        self.acq_wave_note.setText("No waveform preview arrays; evidence image path is not on disk.")
                else:
                    self._select_wave_image(False)
                    self.acq_wave_note.setText("No waveform data for this source (source status: " + state + ").")
            p_times = pw.get("times_s") or []
            p_db = pw.get("power_dbfs") or []
            if len(p_times) >= 2 and len(p_db) >= 2:
                self.power_chart.set_power_data(
                    p_times, p_db,
                    noise_floor_db=pw.get("noise_floor_dbfs"),
                    threshold_db=pw.get("threshold_db"),
                    bursts=regions,
                    selected_index=selected,
                )
            else:
                self.power_chart.set_power_data([], [], None, None)

        # Detection summary
        bursts = src.get("bursts") or []
        pw = src.get("power") or {}
        nf = pw.get("noise_floor_dbfs")
        thr_db = pw.get("threshold_db")
        thr_dbfs = pw.get("threshold_dbfs")
        n = len(bursts)
        self.detection_label.setText(
            f"BURSTS DETECTED: {n}   ·   THRESHOLD: {f'+{thr_db:.1f} dB' if thr_db is not None else '—'} "
            f"({f'{thr_dbfs:.1f} dBFS' if thr_dbfs is not None else '—'})   ·   NOISE FLOOR: {f'{nf:.1f} dBFS' if nf is not None else '—'}   ·   "
            f"AUTOMATIC DETECTION — no manual cropping"
            + (f"   ·   SOURCE: {src.get('source_id')}" if src.get("source_id") else "")
        )

        # Queue table
        self._populate_queue_table(src)
        # Select first burst by default
        if bursts:
            sel = 0 if self._selected_burst_index >= n else self._selected_burst_index
            self._selected_burst_index = sel
            self._select_queue_row_for_burst(sel)
        else:
            self._selected_burst_index = 0
        plot_source(self._selected_burst_index if bursts else None)
        self._render_triage(src)
        self._render_latency(self._overall_latency())

    def _populate_queue_table(self, src: Dict[str, Any]) -> None:
        rows = src.get("queue_rows") or []
        bursts = src.get("bursts") or []
        fs = (src.get("input") or {}).get("sample_rate_hz")
        self._queue_row_burst = []
        self.queue_table.blockSignals(True)
        self.queue_table.setRowCount(len(rows))
        burst_by_id = {str(b.get("burst_id")): i for i, b in enumerate(bursts)}
        for r, q in enumerate(rows):
            idx = burst_by_id.get(str(q.get("burst_id")))
            self._queue_row_burst.append(idx)
            b = bursts[idx] if idx is not None else {}
            start_ms = b.get("start_ms") if b.get("start_ms") is not None else ((q.get("start_sample") or 0) / fs * 1000.0 if fs else None)
            end_ms = b.get("end_ms") if b.get("end_ms") is not None else ((q.get("end_sample") or 0) / fs * 1000.0 if fs else None)
            dur_ms = q.get("duration_ms") if q.get("duration_ms") is not None else b.get("duration_ms")
            lat = q.get("latency_ms") if q.get("latency_ms") is not None else b.get("latency_ms")
            within = q.get("within_target") if q.get("within_target") is not None else b.get("within_target")
            status = q.get("status") or b.get("status") or "—"
            self.queue_table.setItem(r, 0, _make_item(q.get("burst_id") or b.get("burst_id") or "—", T.CYAN, bold=True, mono=True))
            self.queue_table.setItem(r, 1, _make_item(q.get("capture_id") or q.get("source_id") or src.get("source_id") or "—", T.TEXT_SECONDARY, mono=True))
            self.queue_table.setItem(r, 2, _make_item(f"{start_ms:.2f}" if start_ms is not None else "—", T.TEXT, align=Qt.AlignRight | Qt.AlignVCenter))
            self.queue_table.setItem(r, 3, _make_item(f"{end_ms:.2f}" if end_ms is not None else "—", T.TEXT, align=Qt.AlignRight | Qt.AlignVCenter))
            self.queue_table.setItem(r, 4, _make_item(f"{dur_ms:.2f}" if dur_ms is not None else "—", T.TEXT, align=Qt.AlignRight | Qt.AlignVCenter))
            self.queue_table.setItem(r, 5, _make_item(fmt_int(q.get("sample_count")) if q.get("sample_count") is not None else "—", T.TEXT_SECONDARY, align=Qt.AlignRight | Qt.AlignVCenter))
            self.queue_table.setItem(r, 6, _make_item(q.get("queue_entry_utc") or "—", T.TEXT_SECONDARY, mono=True))
            self.queue_table.setItem(r, 7, _make_item(status, _queue_status_color(status), bold=True))
            self.queue_table.setItem(r, 8, _make_item(fmt_ms(lat) if lat is not None else "—", T.GREEN if (lat is not None and within) else (T.RED if lat is not None else T.TEXT_SECONDARY), bold=True, align=Qt.AlignRight | Qt.AlignVCenter))
            self.queue_table.setItem(r, 9, _make_item("PASS" if within else ("FAIL" if within is False else "—"), T.GREEN if within else (T.RED if within is False else T.TEXT_MUTED), bold=True, align=Qt.AlignCenter))
        self.queue_table.blockSignals(False)
        self.queue_table.resizeColumnsToContents()
        # Keep the ID column readable
        self.queue_table.setColumnWidth(0, max(125, self.queue_table.columnWidth(0)))
        self.queue_table.setColumnWidth(6, max(160, self.queue_table.columnWidth(6)))
        h = self.queue_table.horizontalHeader().height() + 6 + sum(max(28, min(44, self.queue_table.rowHeight(r))) for r in range(len(rows)))
        self.queue_table.setFixedHeight(min(max(h, 72), 260))
        self.queue_empty_label.setVisible(len(rows) == 0)
        if not rows:
            self.queue_empty_label.setText(
                "No processing-queue rows for this source"
                + (f" (status: {src.get('status_state')})." if src.get("status_state") not in (None, "COMPLETE") else ".")
            )

    def _on_queue_selection(self) -> None:
        if self._syncing:
            return
        rows = self.queue_table.selectionModel().selectedRows() if self.queue_table.selectionModel() else []
        if not rows:
            return
        r = rows[0].row()
        if 0 <= r < len(self._queue_row_burst) and self._queue_row_burst[r] is not None:
            self._select_burst(self._queue_row_burst[r], from_table=True)

    def _select_queue_row_for_burst(self, burst_index: int) -> None:
        for r, bi in enumerate(self._queue_row_burst):
            if bi == burst_index:
                self.queue_table.blockSignals(True)
                self.queue_table.selectRow(r)
                self.queue_table.blockSignals(False)
                return

    def _select_burst(self, burst_index: int, from_table: bool = False) -> None:
        src = self._display_source
        if src is None:
            return
        bursts = src.get("bursts") or []
        if not bursts:
            return
        burst_index = max(0, min(int(burst_index), len(bursts) - 1))
        self._selected_burst_index = burst_index
        if not from_table:
            self._select_queue_row_for_burst(burst_index)
        else:
            self._select_queue_row_for_burst(burst_index)
        # Update chart selection without re-reading data
        wf = src.get("waveform") or {}
        times = wf.get("times_s") or []
        amp = wf.get("amplitude") or []
        regions = [{"burst_id": b.get("burst_id"), "start_s": b.get("start_s"), "end_s": b.get("end_s")} for b in bursts if b.get("start_s") is not None and b.get("end_s") is not None]
        if len(times) >= 2 and len(amp) >= 2:
            self.acq_waveform.set_bursts(regions, burst_index)
            self.detect_waveform.set_bursts(regions, burst_index)
        self.power_chart.set_bursts(regions, burst_index)
        self._render_triage(src)
        self._update_selected_region(src)

    def _update_selected_region(self, src: Dict[str, Any]) -> None:
        bursts = src.get("bursts") or []
        if not bursts:
            self.selected_region_label.setText("Selected signal region: — (no bursts detected)")
            return
        b = bursts[self._selected_burst_index]
        start = b.get("start_ms")
        end = b.get("end_ms")
        dur = b.get("duration_ms")
        n = b.get("sample_count")
        snr = (b.get("triage") or {}).get("snr_db")
        self.selected_region_label.setText(
            f"SELECTED SIGNAL REGION: {b.get('burst_id')} · start {f'{start:.2f} ms' if start is not None else '—'} · "
            f"end {f'{end:.2f} ms' if end is not None else '—'} · duration {f'{dur:.2f} ms' if dur is not None else '—'} · "
            f"samples {fmt_int(n) if n is not None else '—'}"
            + (f" · SNR {snr:.1f} dB" if snr is not None else "")
            + " — highlighted in cyan/green in the charts above and in the queue table."
        )

    def _render_triage(self, src: Dict[str, Any]) -> None:
        bursts = src.get("bursts") or []
        self._update_selected_region(src)
        if not bursts:
            self.triage_grid.set_items([
                ("Modulation", "—"), ("Confidence", "—"), ("Symbol rate", "—"), ("CFO", "—"),
                ("SNR", "—"), ("Bandwidth", "—"), ("Duration", "—"), ("Latency", "—"),
                ("Status", "—"), ("Within 10 s target", "—"),
            ])
            self.triage_badge.set_status("NOT TESTED")
            self.triage_note.setText(
                "No bursts were detected for this source"
                + (f" (status: {src.get('status_state')})" if src.get("status_state") else "")
                + " — triage cannot be reported."
            )
            self.model_table.setRowCount(0)
            self.model_note.setText("No per-model inference evidence (no detected burst).")
            self.sr_table.setRowCount(0)
            self.xgb_grid.set_items([("XGBoost evidence", "—"), ("Best rate", "—")])
            self.sr_note.setText("No symbol-rate evidence (no detected burst).")
            return
        b = bursts[self._selected_burst_index]
        t = b.get("triage") or {}
        models = b.get("models") or {}
        within = b.get("within_target")
        status = t.get("status") or b.get("status") or "—"
        latency = b.get("latency_ms")
        items = [
            ("Modulation", t.get("modulation") or "—"),
            ("Confidence", fmt_conf(t.get("confidence"))),
            ("Symbol rate", fmt_baud(t.get("baud_hz")) + (f" ({fmt_num0(t.get('baud_hz'))} Baud)" if t.get("baud_hz") else "")),
            ("CFO", f"{t.get('cfo_hz'):+.1f} Hz" if t.get("cfo_hz") is not None else "—"),
            ("SNR", f"{t.get('snr_db'):.1f} dB" if t.get("snr_db") is not None else "—"),
            ("Bandwidth", fmt_hz(t.get("bandwidth_hz")) if t.get("bandwidth_hz") is not None else "—"),
            ("Duration", fmt_ms(t.get("duration_ms")) if t.get("duration_ms") is not None else "—"),
            ("Latency (capture→triage)", fmt_ms(latency) if latency is not None else "—"),
            ("Status", str(status)),
            ("Within 10 s target", "PASS" if within else ("FAIL" if within is False else "—")),
            ("Burst ID / capture", f"{b.get('burst_id')} · {b.get('capture_id') or src.get('source_id')}"),
            ("Triage timestamp", fmt_timestamp(t.get("timestamp_utc"))),
        ]
        self.triage_grid.set_items(items)
        triage_status = "VERIFIED" if (within and t.get("modulation")) else ("FAILED" if within is False else "PARTIAL" if t.get("modulation") else "NOT TESTED")
        # Map triage display to a valid badge status
        if within and t.get("modulation"):
            triage_status = "PASS"
        elif within is False:
            triage_status = "FAIL"
        elif t.get("modulation"):
            triage_status = "PARTIAL"
        else:
            triage_status = "NOT TESTED"
        self.triage_badge.set_status(triage_status, text=("TRIAGE READY · " if triage_status == "PASS" else "") + T.status_text(triage_status))
        self.triage_note.setText(
            f"Selected burst {b.get('burst_id')} · {b.get('sample_count') if b.get('sample_count') is not None else '—'} samples · "
            f"queue entry {fmt_timestamp(b.get('queue_entry_utc'))} · triage ready {fmt_timestamp(t.get('timestamp_utc'))} · "
            f"queue-inclusive latency {fmt_ms(latency) if latency is not None else '—'} (target ≤ 10 s)."
        )

        # Model table
        headers, rows, note = build_model_table(models)
        self.model_table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            for c, val in enumerate(row):
                color = T.CYAN if c == 0 else T.TEXT
                bold = c == 0 or r == 0
                self.model_table.setItem(r, c, _make_item(val, color, bold=bold, align=Qt.AlignCenter if c > 0 else Qt.AlignLeft | Qt.AlignVCenter))
        self.model_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        for c in range(1, 4):
            self.model_table.horizontalHeader().setSectionResizeMode(c, QHeaderView.Stretch)
        self.model_table.resizeRowsToContents()
        hh = self.model_table.horizontalHeader().height() + 8 + sum(max(30, self.model_table.rowHeight(r)) for r in range(len(rows)))
        self.model_table.setFixedHeight(min(max(hh, 80), 260))
        self.model_note.setText(note)

        # Symbol-rate candidates
        cands = b.get("symbol_rate_candidates") or []
        self.sr_table.setRowCount(len(cands))
        for r, c in enumerate(cands):
            rate = c.get("rate_hz")
            self.sr_table.setItem(r, 0, _make_item(c.get("rank") or r + 1, T.CYAN, bold=True, align=Qt.AlignCenter))
            self.sr_table.setItem(r, 1, _make_item(fmt_baud(rate) + (f"  ({rate:,.0f} Hz)" if rate else ""), T.TEXT, bold=True))
            self.sr_table.setItem(r, 2, _make_item(fmt_conf(c.get("score")) if c.get("score") is not None else "—", T.TEXT, align=Qt.AlignRight | Qt.AlignVCenter))
            self.sr_table.setItem(r, 3, _make_item(fmt_num2(c.get("samples_per_symbol")), T.TEXT_SECONDARY, align=Qt.AlignRight | Qt.AlignVCenter))
            sup = c.get("supported_by")
            if isinstance(sup, (list, tuple)):
                sup_txt = ", ".join(str(x) for x in sup)
            elif isinstance(sup, dict):
                sup_txt = ", ".join(f"{k}={v}" for k, v in sup.items())
            else:
                sup_txt = str(sup) if sup not in (None, "") else (c.get("source") or "—")
            self.sr_table.setItem(r, 4, _make_item(sup_txt, T.TEXT_SECONDARY))
        self.sr_table.resizeColumnsToContents()
        self.sr_table.setColumnWidth(0, 48)
        self.sr_table.setColumnWidth(1, 170)
        self.sr_table.setColumnWidth(2, 105)
        self.sr_table.setColumnWidth(3, 105)
        hh = self.sr_table.horizontalHeader().height() + 8 + sum(max(28, min(42, self.sr_table.rowHeight(r))) for r in range(len(cands)))
        self.sr_table.setFixedHeight(min(max(hh, 80), 220))
        xgb = b.get("xgboost") or {}
        if xgb:
            sr_source = str(b.get("triage", {}).get("raw", {}).get("estimated_symbol_rate_hz") or "—")
            self.xgb_grid.set_items([
                ("XGBoost best rate", fmt_baud(xgb.get("best_symbol_rate_hz")) + (f" ({xgb.get('best_symbol_rate_hz'):,.0f} Hz)" if xgb.get("best_symbol_rate_hz") else "")),
                ("XGBoost confidence", fmt_conf(xgb.get("confidence")) if xgb.get("confidence") is not None else "—"),
                ("XGBoost loaded", str(xgb.get("xgboost_model_loaded")) if xgb.get("xgboost_model_loaded") is not None else "—"),
                ("Model version", str(xgb.get("model_version") or "—")),
                ("Evidence source", str(xgb.get("evidence_source") or "—")),
                ("Confidence margin", fmt_num2(xgb.get("confidence_margin"))),
                ("Triage symbol rate (DSP)", fmt_baud(t.get("baud_hz"))),
                ("Status", str(xgb.get("status") or "—")),
            ])
            self.sr_note.setText(
                f"{len(cands)} ranked candidate(s) from the actual XGBoost symbol-rate ranker"
                + (f" · best {fmt_baud(xgb.get('best_symbol_rate_hz'))}" if xgb.get("best_symbol_rate_hz") else "")
                + ". Candidate scores and DSP support come from real inference; no dataset metadata is used."
            )
        else:
            self.xgb_grid.set_items([
                ("XGBoost evidence", "not reported for this burst"),
                ("Triage symbol rate (DSP)", fmt_baud(t.get("baud_hz"))),
            ])
            self.sr_note.setText(
                "XGBoost symbol-rate evidence was not present for this burst; "
                + ("candidates shown are the triage engine's ranked symbol-rate outputs." if cands else "no symbol-rate candidates were reported.")
            )

    def _render_latency(self, latency: Optional[Dict[str, Any]]) -> None:
        if not latency or latency.get("status") == "NOT TESTED":
            self.latency_badge.set_status("NOT TESTED")
            self.lat_avg.set_value("—", "capture completion → triage")
            self.lat_median.set_value("—", "queue-inclusive")
            self.lat_max.set_value("—", "worst burst")
            self.latency_grid.set_items([
                ("Measured", "NOT TESTED — no latency timestamps available"),
                ("Target", "≤ 10 s (10,000 ms) queue-inclusive"),
                ("Bursts meeting target", "— / —"),
                ("Timing reference", "burst capture completion → triage availability (queue-inclusive)"),
            ])
            self.latency_breakdown.setRowCount(0)
            self.latency_note.setText("No latency measurements yet — run R1 replay or load the artifact.")
            return
        status = str(latency.get("status") or "NOT TESTED").upper()
        self.latency_badge.set_status(status if status in {"PASS", "FAIL", "NOT TESTED"} else ("PASS" if latency.get("pass") else "FAIL"))
        avg = latency.get("avg_ms")
        median = latency.get("median_ms")
        mx = latency.get("max_ms")
        target_ms = latency.get("target_ms") or 10000.0
        meeting = latency.get("bursts_meeting_target")
        total = latency.get("total_bursts")
        self.lat_avg.set_value(fmt_ms(avg) if avg is not None else "—", "capture completion → triage", accent=T.GREEN if status == "PASS" else T.CYAN)
        self.lat_median.set_value(fmt_ms(median) if median is not None else "—", "queue-inclusive")
        self.lat_max.set_value(fmt_ms(mx) if mx is not None else "—", f"target ≤ {fmt_ms(target_ms)}", accent=T.GREEN if (mx is not None and mx <= target_ms) else T.AMBER)
        measured = (
            f"{'PASS' if status == 'PASS' else 'FAIL'} — mean {fmt_ms(avg)} ≤ {fmt_ms(target_ms)} target"
            if avg is not None else f"{status} — no mean latency recorded"
        )
        self.latency_grid.set_items([
            ("Measured vs target", measured),
            ("Target", f"≤ 10 s ({fmt_ms(target_ms)}) queue-inclusive"),
            ("Bursts meeting target", f"{meeting if meeting is not None else '—'} / {total if total is not None else '—'}"),
            ("Timing reference", str(latency.get("timing_reference") or "burst capture completion → triage availability (queue-inclusive)")),
            ("Min / P95", f"{fmt_ms(latency.get('min_ms'))} / {fmt_ms(latency.get('p95_ms'))}"),
            ("Bursts measured", str(total) if total is not None else "—"),
        ])
        breakdown = latency.get("breakdown") or []
        self.latency_breakdown.setRowCount(len(breakdown))
        for r, row in enumerate(breakdown):
            self.latency_breakdown.setItem(r, 0, _make_item(row.get("label") or row.get("key"), T.TEXT, bold=True))
            self.latency_breakdown.setItem(r, 1, _make_item(fmt_ms(row.get("mean_ms")) if row.get("mean_ms") is not None else "—", T.TEXT, align=Qt.AlignRight | Qt.AlignVCenter))
            self.latency_breakdown.setItem(r, 2, _make_item(fmt_ms(row.get("median_ms")) if row.get("median_ms") is not None else "—", T.TEXT_SECONDARY, align=Qt.AlignRight | Qt.AlignVCenter))
            self.latency_breakdown.setItem(r, 3, _make_item(fmt_ms(row.get("max_ms")) if row.get("max_ms") is not None else "—", T.TEXT_SECONDARY, align=Qt.AlignRight | Qt.AlignVCenter))
            self.latency_breakdown.setItem(r, 4, _make_item(row.get("count") if row.get("count") is not None else "—", T.TEXT_SECONDARY, align=Qt.AlignCenter))
        hh = self.latency_breakdown.horizontalHeader().height() + 8 + sum(max(26, min(40, self.latency_breakdown.rowHeight(r))) for r in range(len(breakdown)))
        self.latency_breakdown.setFixedHeight(min(max(hh, 82), 320)) if breakdown else self.latency_breakdown.setFixedHeight(0)
        self.latency_breakdown.setVisible(bool(breakdown))
        self.latency_note.setText(
            "Target ≤ 10 s queue-inclusive (capture completion → triage availability). "
            + ("All measured bursts meet the target." if status == "PASS" else "One or more bursts exceeded the target; reported honestly as FAIL.")
            + " Breakdown rows are measured stage timings from the engine (mean/median/max/count)."
        )

    # ============================================================ cards + table
    def _card_sources(self) -> Dict[str, Dict[str, Any]]:
        """Real OTA sources A/B/C = artifact + session results (+ discovered manifest fallback)."""
        cards: Dict[str, Dict[str, Any]] = {}
        for src in self._r1.get("real_sources", []) or []:
            if src.get("is_synthetic"):
                continue
            slot = src.get("slot")
            if slot in {"A", "B", "C"}:
                cards[slot] = self._results.get(src.get("source_id"), src)
        # New session results for real OTA sources (not in artifact)
        for src in self._results.values():
            if src.get("is_synthetic") or not (src.get("is_real_ota") or src.get("is_live")):
                continue
            slot = src.get("slot") if src.get("slot") in {"A", "B", "C"} else None
            if slot and slot not in cards:
                cards[slot] = src
        # Discovered manifest files fill missing slots (not yet analyzed)
        for dsrc in self._discovered_ota_sources():
            slot = dsrc.get("slot") if dsrc.get("slot") in {"A", "B", "C"} else None
            if slot and slot not in cards:
                cards[slot] = dsrc
        return cards

    def _render_cards(self) -> None:
        # Clear old cards
        while self.cards_layout.count():
            item = self.cards_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.transmission_cards = {}
        cards = self._card_sources()
        for slot in ("A", "B", "C"):
            src = cards.get(slot)
            frame = QFrame()
            frame.setObjectName("InnerCard")
            frame.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
            lay = QVBoxLayout(frame)
            lay.setContentsMargins(11, 9, 11, 10)
            lay.setSpacing(5)
            if src is None:
                hdr = QLabel(f"TRANSMISSION {slot}")
                hdr.setStyleSheet(f"color: {T.CYAN}; font-size: 11px; font-weight: 800; letter-spacing: 1px;")
                lay.addWidget(hdr)
                msg = QLabel("No distinct real OTA source recorded for this slot yet.")
                msg.setWordWrap(True)
                msg.setObjectName("Muted")
                lay.addWidget(msg)
                self.cards_layout.addWidget(frame, 1)
                continue
            is_live = bool(src.get("is_live"))
            cls = str(src.get("classification") or "RECORDED OTA REPLAY")
            top = QHBoxLayout()
            top.setSpacing(6)
            hdr = QLabel(f"TRANSMISSION {slot}")
            hdr.setStyleSheet(f"color: {T.CYAN}; font-size: 12px; font-weight: 800; letter-spacing: 1px;")
            top.addWidget(hdr)
            top.addStretch(1)
            top.addWidget(TypeBadge(cls))
            lay.addLayout(top)

            title = QLabel(str(src.get("label") or src.get("source_id") or "—"))
            title.setWordWrap(True)
            title.setStyleSheet(f"color: {T.TEXT}; font-size: 12px; font-weight: 700;")
            lay.addWidget(title)

            live_txt = "LIVE RF (receiver)" if is_live else "RECORDED OTA REPLAY — not live RF"
            live_lbl = QLabel(live_txt)
            live_lbl.setStyleSheet(f"color: {T.GREEN if is_live else T.AMBER}; font-size: 10px; font-weight: 700;")
            lay.addWidget(live_lbl)

            prov = src.get("provenance") or {}
            inp = src.get("input") or {}
            prov_lines = []
            if prov.get("recording_device"):
                prov_lines.append(f"Device: {prov.get('recording_device')}")
            if prov.get("recording_date"):
                prov_lines.append(f"Date: {prov.get('recording_date')}")
            if prov.get("source_url"):
                prov_lines.append(f"Source: {prov.get('source_url')}")
            if prov.get("license"):
                prov_lines.append(f"License: {prov.get('license')}")
            sha = inp.get("sha256") or prov.get("sha256")
            if sha:
                prov_lines.append(f"SHA-256: {str(sha)[:20]}…")
            meta_bits = []
            if inp.get("center_freq_hz") or prov.get("center_freq_hz"):
                meta_bits.append(fmt_hz(inp.get("center_freq_hz") or prov.get("center_freq_hz")))
            if inp.get("sample_rate_hz") or prov.get("sample_rate_hz"):
                meta_bits.append(fmt_rate(inp.get("sample_rate_hz") or prov.get("sample_rate_hz")))
            if inp.get("duration_s") or prov.get("duration_s"):
                meta_bits.append(fmt_s(inp.get("duration_s") or prov.get("duration_s")))
            if meta_bits:
                prov_lines.append(" · ".join(meta_bits))
            prov_lbl = QLabel("\n".join(prov_lines) if prov_lines else "Provenance not reported yet")
            prov_lbl.setWordWrap(True)
            prov_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            prov_lbl.setStyleSheet(f"color: {T.TEXT_SECONDARY}; font-size: 10px;")
            lay.addWidget(prov_lbl)

            bursts = src.get("bursts") or []
            if bursts:
                tri = bursts[0].get("triage") or {}
                lat = src.get("latency") or {}
                analysis_txt = (
                    f"Bursts {len(bursts)} · {tri.get('modulation') or '—'} @ {fmt_baud(tri.get('baud_hz'))}"
                    + (f" · CFO {tri.get('cfo_hz'):+.0f} Hz" if tri.get("cfo_hz") is not None else "")
                    + (f" · SNR {tri.get('snr_db'):.1f} dB" if tri.get("snr_db") is not None else "")
                    + (f" · mean latency {fmt_ms(lat.get('avg_ms'))}" if lat.get("avg_ms") is not None else "")
                )
            else:
                analysis_txt = "Not yet analyzed in this session — press REPLAY to run the real engine."
            ana = QLabel(analysis_txt)
            ana.setWordWrap(True)
            ana.setStyleSheet(f"color: {T.TEXT}; font-size: 10px; font-weight: 600;")
            lay.addWidget(ana)

            btns = QHBoxLayout()
            btns.setSpacing(5)
            btn_replay = make_button("REPLAY", "RunBtn")
            btn_replay.setToolTip(f"Replay transmission {slot} through the real R1 engine")
            btn_replay.clicked.connect(lambda _=False, s=slot: self._replay_card(s))
            btns.addWidget(btn_replay)
            btn_analyze = make_button("ANALYZE", "MiniBtn")
            btn_analyze.setToolTip(f"Select transmission {slot} and show its analysis (runs the engine if not yet analyzed)")
            btn_analyze.clicked.connect(lambda _=False, s=slot: self._analyze_card(s))
            btns.addWidget(btn_analyze)
            btn_prov = make_button("PROVENANCE", "GhostBtn")
            btn_prov.clicked.connect(lambda _=False, s=slot: self._show_source_provenance(s))
            btns.addWidget(btn_prov)
            btns.addStretch(1)
            lay.addLayout(btns)

            frame.setToolTip(f"Transmission {slot} · {src.get('source_id')}")
            self.cards_layout.addWidget(frame, 1)
            self.transmission_cards[slot] = {
                "frame": frame,
                "source": src,
                "source_id": src.get("source_id"),
                "btn_replay": btn_replay,
                "btn_analyze": btn_analyze,
                "btn_provenance": btn_prov,
            }
        self.cards_layout.addStretch(0)
        # Comparison table
        self.comparison_table.setRowCount(3)
        for i, slot in enumerate(("A", "B", "C")):
            src = cards.get(slot)
            if not src:
                for c in range(7):
                    self.comparison_table.setItem(i, c, _make_item("—", T.TEXT_MUTED))
                self.comparison_table.setItem(i, 0, _make_item(f"{slot} · not recorded", T.TEXT_MUTED, bold=True))
                continue
            cls = str(src.get("classification") or "")
            src_name = f"{slot} · {src.get('label') or src.get('source_id')} ({'LIVE' if src.get('is_live') else 'RECORDED'})"
            bursts = src.get("bursts") or []
            tri = (bursts[0].get("triage") or {}) if bursts else {}
            lat = (src.get("latency") or {}).get("avg_ms") if src.get("latency") else None
            if lat is None and src.get("bursts"):
                vals = [b.get("latency_ms") for b in bursts if b.get("latency_ms") is not None]
                lat = sum(vals) / len(vals) if vals else None
            self.comparison_table.setItem(i, 0, _make_item(src_name, T.TEXT, bold=True))
            self.comparison_table.setItem(i, 1, _make_item(len(bursts) if bursts else "—", T.TEXT, align=Qt.AlignCenter))
            self.comparison_table.setItem(i, 2, _make_item(tri.get("modulation") or "—", T.CYAN, bold=True, align=Qt.AlignCenter))
            self.comparison_table.setItem(i, 3, _make_item(fmt_baud(tri.get("baud_hz")) if tri.get("baud_hz") else "—", T.TEXT, align=Qt.AlignRight | Qt.AlignVCenter))
            self.comparison_table.setItem(i, 4, _make_item(f"{tri.get('cfo_hz'):+.1f} Hz" if tri.get("cfo_hz") is not None else "—", T.TEXT, align=Qt.AlignRight | Qt.AlignVCenter))
            self.comparison_table.setItem(i, 5, _make_item(f"{tri.get('snr_db'):.1f} dB" if tri.get("snr_db") is not None else "—", T.TEXT, align=Qt.AlignRight | Qt.AlignVCenter))
            self.comparison_table.setItem(i, 6, _make_item(fmt_ms(lat) if lat is not None else "—", T.GREEN if (lat is not None and lat <= 10000) else (T.RED if lat is not None else T.TEXT_SECONDARY), bold=True, align=Qt.AlignRight | Qt.AlignVCenter))
        self.comparison_table.resizeColumnsToContents()
        self.comparison_table.setColumnWidth(0, max(300, self.comparison_table.columnWidth(0)))
        hh = self.comparison_table.horizontalHeader().height() + 8 + sum(max(28, self.comparison_table.rowHeight(r)) for r in range(3))
        self.comparison_table.setFixedHeight(hh)
        self._render_live_captures()
        self._render_req_strip()

    def _render_live_captures(self) -> None:
        """Renders genuine live RF evidence (L1/L2/L3) separately from recorded A/B/C."""
        eff = self._effective_r1()
        live_srcs = list(eff.get("live_sources") or [])
        self.live_card.setVisible(bool(live_srcs))
        self.live_table.setRowCount(len(live_srcs))
        if not live_srcs:
            self.live_note.setText("No genuine live RF capture is present in the loaded artifact.")
            return
        freqs = []
        for i, src in enumerate(live_srcs):
            prov = src.get("provenance") or {}
            inp = src.get("input") or {}
            sm = src.get("summary") or {}
            bursts = src.get("bursts") or []
            tri = (bursts[0].get("triage") or {}) if bursts else {}
            slot = str(src.get("slot") or f"L{i + 1}")
            freq_khz = prov.get("kiwi_freq_khz")
            if freq_khz is None and inp.get("center_freq_hz") is not None:
                try:
                    freq_khz = float(inp["center_freq_hz"]) / 1000.0
                except Exception:
                    freq_khz = None
            if freq_khz is not None:
                freqs.append(f"{float(freq_khz):g} kHz")
            host = prov.get("kiwi_host") or ""
            port = prov.get("kiwi_port")
            host_txt = f"{host}:{port}" if host and port else (host or "—")
            samples = inp.get("samples") or sm.get("samples_processed")
            lat = sm.get("max_capture_completion_to_triage_ms")
            vals = [
                (slot, T.CYAN, True, Qt.AlignCenter),
                (src.get("label") or src.get("source_id") or "—", T.TEXT, True, Qt.AlignLeft | Qt.AlignVCenter),
                (f"{float(freq_khz):g} kHz" if freq_khz is not None else "—", T.TEXT, False, Qt.AlignRight | Qt.AlignVCenter),
                (host_txt, T.TEXT_SECONDARY, False, Qt.AlignLeft | Qt.AlignVCenter),
                (fmt_int(samples), T.TEXT, False, Qt.AlignRight | Qt.AlignVCenter),
                (str(sm.get("bursts_detected", "—")), T.TEXT, False, Qt.AlignCenter),
                (tri.get("modulation") or sm.get("dominant_modulation") or "—", T.CYAN, True, Qt.AlignCenter),
                (fmt_baud(tri.get("baud_hz")) if tri.get("baud_hz") else "—", T.TEXT, False, Qt.AlignRight | Qt.AlignVCenter),
                (f"{tri.get('cfo_hz'):+.1f} Hz" if tri.get("cfo_hz") is not None else "—", T.TEXT, False, Qt.AlignRight | Qt.AlignVCenter),
                (f"{tri.get('snr_db'):.1f} dB" if tri.get("snr_db") is not None else "—", T.TEXT, False, Qt.AlignRight | Qt.AlignVCenter),
                (fmt_ms(lat) if lat is not None else "—", T.GREEN if (lat is not None and lat <= 10000) else T.TEXT, True, Qt.AlignRight | Qt.AlignVCenter),
            ]
            for c, (txt, color, bold, align) in enumerate(vals):
                self.live_table.setItem(i, c, _make_item(txt, color, bold=bold, align=align))
            btn = make_button("SHOW EVIDENCE", "MiniBtn")
            btn.setToolTip(f"Load live RF capture {slot} (remote KiwiSDR) into the acquisition panel")
            btn.clicked.connect(lambda _=False, sid=src.get("source_id"), sl=slot: self._show_live_source(sid, sl))
            self.live_table.setCellWidget(i, 11, btn)
        self.live_table.resizeColumnsToContents()
        self.live_table.setColumnWidth(1, max(220, min(330, self.live_table.columnWidth(1))))
        self.live_table.setColumnWidth(11, 138)
        hh = self.live_table.horizontalHeader().height() + 10 + sum(max(30, self.live_table.rowHeight(r)) for r in range(len(live_srcs)))
        self.live_table.setFixedHeight(max(110, min(hh, 260)))
        self.live_note.setText(
            f"{len(live_srcs)} distinct genuine live RF transmissions captured in real time at "
            + ", ".join(freqs)
            + " from a remote public KiwiSDR network receiver (receive-only over the internet; NOT a local RTL-SDR, NOT recorded replay). "
            "Select any row's SHOW EVIDENCE to inspect the real acquisition, bursts, triage cards and model evidence. "
            "Recorded transmissions A/B/C above are replay and are not counted as live RF."
        )

    def _show_live_source(self, source_id: Optional[str], slot: Optional[str] = None) -> None:
        self._cleared = False
        self._syncing = True
        idx = self.category_combo.findData("LIVE SDR")
        if idx >= 0:
            self.category_combo.setCurrentIndex(idx)
        self._syncing = False
        self._populate_captures(prefer_slot=slot)
        if source_id:
            for i in range(self.capture_combo.count()):
                data = self.capture_combo.itemData(i)
                if isinstance(data, dict) and str(data.get("source_id")) == str(source_id):
                    self.capture_combo.setCurrentIndex(i)
                    self._selected_option = data
                    break
        self._render_selected()
        self.scroll.verticalScrollBar().setValue(0)
        self.run_banner.set_kind("ok")
        self.run_banner.set_text(
            f"Showing genuine live RF evidence from {slot or ''} ({source_id}). Live reception is remote public KiwiSDR, receive-only; "
            "press START / REPLAY to capture a new live stream at this frequency."
        )

    def _replay_card(self, slot: str) -> None:
        info = self.transmission_cards.get(slot)
        if not info:
            return
        src = info.get("source") or {}
        is_live = bool(src.get("is_live"))
        request = {
            "category": "LIVE SDR" if is_live else "RECORDED OTA REPLAY",
            "ui_category": "RECORDED OTA REPLAY",
            "source_id": src.get("source_id"),
            "label": src.get("label"),
            "path": src.get("input", {}).get("file"),
            "slot": slot,
            "metadata": {
                "sample_rate_hz": src.get("input", {}).get("sample_rate_hz"),
                "center_freq_hz": src.get("input", {}).get("center_freq_hz"),
                "duration_s": src.get("input", {}).get("duration_s"),
            },
            "provenance": src.get("provenance") or {},
            "is_real_ota": True,
            "is_synthetic": False,
        }
        # Make selection consistent with the replay
        self._syncing = True
        self._cleared = False
        idx = self.category_combo.findData("LIVE SDR" if is_live else "RECORDED OTA REPLAY")
        if idx >= 0 and self.category_combo.currentIndex() != idx:
            self.category_combo.setCurrentIndex(idx)
            self._syncing = False
            self._populate_captures(prefer_slot=slot)
        else:
            self._syncing = False
        self.run_banner.set_kind("info")
        self.run_banner.set_text(f"Replaying transmission {slot} ({src.get('label') or src.get('source_id')}) through the real R1 engine…")
        self._start_request(request)

    def _analyze_card(self, slot: str) -> None:
        info = self.transmission_cards.get(slot)
        if not info:
            return
        src = info.get("source") or {}
        if not src.get("bursts"):
            # No analysis yet -> run the engine (no dead button)
            self._replay_card(slot)
            return
        self._cleared = False
        is_live = bool(src.get("is_live"))
        self._syncing = True
        idx = self.category_combo.findData("LIVE SDR" if is_live else "RECORDED OTA REPLAY")
        if idx >= 0:
            self.category_combo.setCurrentIndex(idx)
        self._syncing = False
        self._populate_captures(prefer_slot=slot)
        self._render_selected()
        self.run_banner.set_kind("info")
        self.run_banner.set_text(f"Showing artifact analysis for transmission {slot} ({src.get('source_id')}). Use REPLAY to re-run it with the real engine.")
        self.scroll.verticalScrollBar().setValue(0)

    def _show_source_provenance(self, slot: str) -> None:
        info = self.transmission_cards.get(slot)
        if not info:
            return
        src = info.get("source") or {}
        prov = src.get("provenance") or {}
        inp = src.get("input") or {}
        lines = [
            f"Transmission slot: {slot}",
            f"Source ID: {src.get('source_id')}",
            f"Label: {src.get('label')}",
            f"Classification: {src.get('classification')}",
            f"Live RF: {bool(src.get('is_live'))} (recorded OTA replay is NOT live RF)",
            f"Input file: {inp.get('file') or prov.get('local_file') or '—'}",
            f"Format: {inp.get('format') or '—'}",
            f"SHA-256: {inp.get('sha256') or prov.get('sha256') or '—'}",
            f"Center frequency: {fmt_hz(inp.get('center_freq_hz') or prov.get('center_freq_hz'))}",
            f"Sample rate: {fmt_rate(inp.get('sample_rate_hz') or prov.get('sample_rate_hz'))}",
            f"Duration: {fmt_s(inp.get('duration_s') or prov.get('duration_s'))}",
            f"Source URL: {prov.get('source_url') or '—'}",
            f"Source page: {prov.get('source_page_url') or '—'}",
            f"Recording device: {prov.get('recording_device') or '—'}",
            f"Recording date: {prov.get('recording_date') or '—'}",
            f"License: {prov.get('license') or '—'}",
            f"Attribution: {prov.get('attribution') or '—'}",
            f"Notes: {prov.get('notes') or '—'}",
        ]
        from .common import TextDetailDialog

        dlg = TextDetailDialog(
            f"Transmission {slot} provenance — {src.get('source_id')}",
            "\n".join(lines),
            parent=self,
            subtitle="Declared over-the-air recording provenance (live reception is not claimed unless explicitly established).",
            path=inp.get("file") or prov.get("local_file"),
        )
        dlg.exec()

    # ================================================================ provenance
    def _render_provenance(self) -> None:
        r1 = self._effective_r1()
        if not r1 or not r1.get("present"):
            self.prov_grid.set_items([
                ("R1 artifact", f"NOT GENERATED — expected {relpath(artifact_paths()['r1'])}"),
                ("Engine", "phase2/mentor_demo/r1_engine.py"),
                ("Live reception", "not probed yet"),
            ])
            self.btn_open_r1.setEnabled(artifact_paths()["r1"].is_file())
            self.btn_open_wave_png.setEnabled(bool(self._waveform_png and resolve_path(self._waveform_png) and resolve_path(self._waveform_png).is_file()))
            return
        live = r1.get("live_reception") or {}
        env = r1.get("environment") or {}
        items = [
            ("R1 artifact", relpath(r1.get("path")) if r1.get("path") else R1_ARTIFACT_NAME),
            ("Run ID", r1.get("run_id") or "—"),
            ("Generated (UTC)", fmt_timestamp(r1.get("generated_at_utc"))),
            ("Live reception status", str(live.get("status") or ("LIVE" if r1.get("live_established") else "NOT ESTABLISHED"))),
            ("Official live RF demonstrated", str(bool(live.get("official_live_reception_demonstrated"))) if live else "—"),
            ("Recorded OTA replay is live RF", str(bool(live.get("recorded_ota_replay_is_live_rf", False))) if live else "—"),
            ("RTL-SDR probe", self._probe_text(live.get("rtl_sdr")) if live else "—"),
            ("KiwiSDR probe", self._probe_text(live.get("kiwisdr")) if live else "—"),
            ("Environment", " · ".join(f"{k}={v}" for k, v in list(env.items())[:5]) if env else "—"),
            ("Limitations", " · ".join(str(x) for x in (r1.get("limitations") or [])[:4]) or "—"),
            ("Synthetic reference", "present and separated — never shown as real OTA" if r1.get("synthetic_source") else "not recorded"),
            ("Waveform evidence", str(r1.get("waveform_png") or "—")),
        ]
        self.prov_grid.set_items(items)
        self.btn_open_r1.setEnabled(Path(str(artifact_paths()["r1"])).is_file())
        wp = r1.get("waveform_png")
        self.btn_open_wave_png.setEnabled(bool(wp and resolve_path(wp) and resolve_path(wp).is_file()))

    def _open_artifact(self, path: Any) -> None:
        rp = resolve_path(path)
        if rp and rp.is_file():
            from .common import ArtifactPreviewDialog

            ArtifactPreviewDialog(rp, parent=self).exec()
        else:
            QMessageBox.information(
                self,
                "Artifact not generated yet",
                f"The artifact is not on disk yet:\n{rp or path}\n\nIt will appear here automatically once the producing run completes and the artifact is refreshed.",
            )

    def _open_waveform_png(self) -> None:
        wp = self._waveform_png
        if not wp:
            self.run_banner.set_kind("info")
            self.run_banner.set_text("No waveform evidence PNG is recorded in the R1 artifact yet.")
            return
        rp = resolve_path(wp)
        if rp and rp.is_file():
            from .common import ArtifactPreviewDialog

            ArtifactPreviewDialog(rp, parent=self, title="R1 waveform evidence").exec()
        else:
            self.run_banner.set_kind("warn")
            self.run_banner.set_text(f"Waveform evidence image is not on disk: {wp}")


# small formatting helpers kept local to avoid widening the public common API
def fmt_num0(value: Any) -> str:
    try:
        return f"{float(value):,.0f}"
    except (TypeError, ValueError):
        return "—"


def fmt_num2(value: Any) -> str:
    try:
        return f"{float(value):.2f}"
    except (TypeError, ValueError):
        return "—"
