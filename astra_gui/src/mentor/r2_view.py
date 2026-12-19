"""R2 — Blind Recovery Benchmark view.

Renders the verified official R2 artifact (and, clearly marked, the quick
diagnostic): dataset configuration, classification accuracy vs SNR, confusion
matrix, per-modulation CRC recovery, Top-1 vs Top-K comparison, detailed
captures, the single-capture blind recovery demo and full provenance.

The benchmark can be run from the UI in a background QThread via
phase2.mentor_demo.r2_benchmark; progress (completed/total, modulation/SNR,
elapsed, ETA, failed, state) is streamed from the runner callback.
"""

from __future__ import annotations

import csv
import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt, Signal
from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QTableView,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import tokens as T
from .charts import ConfusionMatrixChart, GroupedBarChart, LineChart
from .common import (
    ArtifactPreviewDialog,
    Banner,
    Card,
    KeyValueGrid,
    StatTile,
    StatusBadge,
    apply_mentor_style,
    fmt_baud,
    fmt_conf,
    fmt_hz,
    fmt_int,
    fmt_ms,
    fmt_num,
    fmt_pct,
    fmt_s,
    fmt_timestamp,
    make_button,
    open_folder_for,
    open_path_external,
    resolve_path,
    scroll_page,
)
from .loaders import (
    ARTIFACT_DIR,
    QUICK_ARTIFACT_NAME,
    R2_ARTIFACT_NAME,
    discover_extras,
    load_r1,
    load_r2,
    load_r2_quick,
    load_requirements,
    normalize_candidate_evidence,
    normalize_status,
    quick_artifact_path,
    r2_derived_statuses,
    relpath,
    to_bool_loose,
)
from .workers import R2BenchmarkWorker, SingleCaptureWorker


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


def _bool_text(value: Optional[bool], true_txt: str = "PASS", false_txt: str = "FAIL") -> Tuple[str, str]:
    if value is True:
        return true_txt, T.GREEN
    if value is False:
        return false_txt, T.RED
    return "—", T.TEXT_MUTED


def _rt(value: Any) -> str:
    return f"{value:+.2f} pp" if value is not None else "—"


# ---------------------------------------------------------------------------
# Capture table model
# ---------------------------------------------------------------------------

_CAPTURE_COLUMNS = [
    ("Capture ID", "capture_id"),
    ("Ref mod", "modulation"),
    ("SNR (dB)", "snr_db"),
    ("Fusion pred", "predicted_modulation"),
    ("1D pred", "pred_1d"),
    ("2D pred", "pred_2d"),
    ("Top-1", "correct"),
    ("Top-3", "top3_correct"),
    ("Top-1 CRC", "crc_top1"),
    ("Top-K CRC", "crc_topk"),
    ("Payload exact", "payload_exact"),
    ("FP", "false_positive"),
    ("Cands", "candidates_evaluated"),
    ("Top-K winner", "topk_winner"),
    ("Latency", "latency_ms"),
    ("Failed / reason", "topk_failed_reason"),
]


class CaptureTableModel(QAbstractTableModel):
    """Read-only table model over normalized R2 capture rows."""

    def __init__(self, rows: Optional[List[Dict[str, Any]]] = None, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.rows: List[Dict[str, Any]] = list(rows or [])

    def set_rows(self, rows: List[Dict[str, Any]]) -> None:
        self.beginResetModel()
        self.rows = list(rows or [])
        self.endResetModel()

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(self.rows)

    def columnCount(self, parent: QModelIndex = QModelIndex()) -> int:  # noqa: N802
        return 0 if parent.isValid() else len(_CAPTURE_COLUMNS)

    def headerData(self, section: int, orientation: Qt.Orientation, role: int = Qt.DisplayRole):  # noqa: N802
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            if 0 <= section < len(_CAPTURE_COLUMNS):
                return _CAPTURE_COLUMNS[section][0]
        return None

    def data(self, index: QModelIndex, role: int = Qt.DisplayRole):
        if not index.isValid() or index.row() >= len(self.rows):
            return None
        row = self.rows[index.row()]
        _label, key = _CAPTURE_COLUMNS[index.column()]
        val = row.get(key)
        if role == Qt.DisplayRole:
            if key in {"correct", "top3_correct", "crc_top1", "crc_topk", "payload_exact", "false_positive"}:
                if val is True:
                    return "PASS"
                if val is False:
                    return "FAIL" if key != "false_positive" else "YES"
                return "—"
            if key == "snr_db":
                return f"{val:.0f}" if isinstance(val, (int, float)) else "—"
            if key == "latency_ms":
                return fmt_ms(val) if val is not None else "—"
            if key in {"pred_1d", "pred_2d", "predicted_modulation", "modulation"}:
                return val if val not in (None, "") else "—"
            if key == "candidates_evaluated":
                return str(val) if val is not None else "—"
            if key == "topk_winner":
                return str(val) if val not in (None, "") else "—"
            if key == "topk_failed_reason":
                return str(val) if val not in (None, "") else "—"
            return "—" if val is None else str(val)
        if role == Qt.ForegroundRole:
            if key in {"correct", "top3_correct", "crc_top1", "crc_topk", "payload_exact"}:
                if val is True:
                    return QBrush(QColor(T.GREEN))
                if val is False:
                    return QBrush(QColor(T.RED))
                return QBrush(QColor(T.TEXT_MUTED))
            if key == "false_positive":
                if val is True:
                    return QBrush(QColor(T.RED))
                if val is False:
                    return QBrush(QColor(T.GREEN))
                return QBrush(QColor(T.TEXT_MUTED))
            if key in {"capture_id"}:
                return QBrush(QColor(T.CYAN))
            if key in {"modulation", "snr_db"}:
                return QBrush(QColor(T.TEXT))
            return QBrush(QColor(T.TEXT))
        if role == Qt.TextAlignmentRole:
            if key in {"correct", "top3_correct", "crc_top1", "crc_topk", "payload_exact", "false_positive", "snr_db", "candidates_evaluated"}:
                return int(Qt.AlignCenter)
            if key in {"latency_ms"}:
                return int(Qt.AlignRight | Qt.AlignVCenter)
        return None


# ---------------------------------------------------------------------------
# Detailed results dialog
# ---------------------------------------------------------------------------

def _pretty_raw(raw: Any, limit: int = 450_000) -> str:
    try:
        text = json.dumps(raw, indent=2, ensure_ascii=False, default=str)
    except Exception:
        text = str(raw)
    if len(text) > limit:
        text = text[:limit] + f"\n\n… [preview truncated at {limit:,} chars; open the artifact externally for the full JSON]"
    return text


class DetailedResultsDialog(QDialog):
    """Detailed R2 results: full capture table, per-mod recovery, raw JSON and demo evidence."""

    def __init__(self, r2: Optional[Dict[str, Any]], parent: Optional[QWidget] = None):
        super().__init__(parent)
        apply_mentor_style(self)
        self.r2 = r2 or {}
        self.setWindowTitle("R2 — Detailed Benchmark Results")
        self.resize(1280, 840)
        self.setMinimumSize(900, 620)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        header = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(2)
        title = QLabel("R2 — DETAILED BENCHMARK RESULTS")
        title.setStyleSheet(f"color: {T.TEXT}; font-size: 17px; font-weight: 800; letter-spacing: 1px;")
        col.addWidget(title)
        mode = str(self.r2.get("mode") or "unknown").upper()
        sub_txt = f"run {self.r2.get('run_id') or '—'} · mode {mode} · generated {fmt_timestamp(self.r2.get('generated_at_utc'))}"
        if self.r2.get("is_quick"):
            sub_txt += " · QUICK DIAGNOSTIC (not official evidence)"
        sub = QLabel(sub_txt)
        sub.setObjectName("Muted")
        sub.setWordWrap(True)
        col.addWidget(sub)
        header.addLayout(col, 1)
        root.addLayout(header)

        tabs = QTabWidget()
        root.addWidget(tabs, 1)

        # Captures tab
        cap_page = QWidget()
        cap_lay = QVBoxLayout(cap_page)
        cap_lay.setContentsMargins(10, 10, 10, 10)
        cap_lay.setSpacing(6)
        rows = self.r2.get("captures") or []
        info = QLabel(f"{len(rows)} capture row(s) — double-click a row to inspect its full record. Reference modulation/SNR are shown here for analysis; blind inference never received them.")
        info.setObjectName("Muted")
        info.setWordWrap(True)
        cap_lay.addWidget(info)
        self.captures_model = CaptureTableModel(rows, self)
        self.captures_view = QTableView()
        self.captures_view.setModel(self.captures_model)
        self.captures_view.setAlternatingRowColors(True)
        self.captures_view.setSelectionBehavior(QTableView.SelectRows)
        self.captures_view.setEditTriggers(QTableView.NoEditTriggers)
        self.captures_view.verticalHeader().setVisible(False)
        self.captures_view.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.captures_view.setColumnWidth(0, 130)
        self.captures_view.setColumnWidth(15, 260)
        self.captures_view.doubleClicked.connect(self._on_capture_double_clicked)
        cap_lay.addWidget(self.captures_view, 1)
        tabs.addTab(cap_page, f"CAPTURES ({len(rows)})")

        # Recovery tab
        rec_page, _rp, rec_lay = scroll_page()
        rec_rows = self.r2.get("recovery_rows") or []
        rec_top1 = self.r2.get("recovery_rows_top1") or []
        path_txt = self.r2.get("recovery_path") or "Top-K evidence beam"
        rec_lay.addWidget(Banner(
            f"Primary recovery path: {path_txt}. Per-modulation CRC pass at SNR ≥ 12 dB; failed and frame-not-found captures stay in the denominator. "
            f"Target: ≥ {fmt_pct(self.r2.get('recovery_target', 80))}.",
            kind="info",
        ))
        rec_lay.addWidget(self._build_recovery_table("PER-MODULATION RECOVERY @ SNR ≥ 12 dB (primary path)", rec_rows))
        if rec_top1:
            rec_lay.addWidget(self._build_recovery_table("TOP-1 ONLY PER-MODULATION RECOVERY @ SNR ≥ 12 dB (comparison baseline)", rec_top1))
        rec_lay.addStretch(1)
        tabs.addTab(rec_page, "PER-MOD RECOVERY")

        # Raw JSON tab
        json_page = QWidget()
        json_lay = QVBoxLayout(json_page)
        json_lay.setContentsMargins(10, 10, 10, 10)
        raw_edit = QPlainTextEdit()
        raw_edit.setReadOnly(True)
        raw_edit.setLineWrapMode(QPlainTextEdit.NoWrap)
        raw_edit.setPlainText(_pretty_raw(self.r2.get("raw") or self.r2))
        json_lay.addWidget(raw_edit, 1)
        tabs.addTab(json_page, "ARTIFACT JSON")

        # Demo evidence tab
        demo_page = QWidget()
        demo_lay = QVBoxLayout(demo_page)
        demo_lay.setContentsMargins(10, 10, 10, 10)
        demo_edit = QPlainTextEdit()
        demo_edit.setReadOnly(True)
        demo_edit.setLineWrapMode(QPlainTextEdit.NoWrap)
        demo_raw = self.r2.get("captures_demo") or (self.r2.get("examples") or {}).get("raw") or {}
        demo_edit.setPlainText(_pretty_raw(demo_raw))
        demo_lay.addWidget(demo_edit, 1)
        tabs.addTab(demo_page, "DEMO EVIDENCE")

        # Bottom buttons
        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        note = QLabel("All tables and JSON above are rendered from the real artifact on disk (no synthetic rows).")
        note.setObjectName("Muted")
        note.setWordWrap(True)
        bottom.addWidget(note, 1)
        art = self.r2.get("artifacts") or {}
        json_path = resolve_path(art.get("json")) if art.get("json") else None
        if json_path is None:
            json_path = resolve_path(self.r2.get("path")) if self.r2.get("path") else None
        btn_json = make_button("OPEN ARTIFACT JSON", "GhostBtn")
        btn_json.setEnabled(bool(json_path and json_path.is_file()))
        btn_json.clicked.connect(lambda: ArtifactPreviewDialog(json_path, parent=self).exec() if (json_path and json_path.is_file()) else None)
        bottom.addWidget(btn_json)
        btn_folder = make_button("OPEN ARTIFACT FOLDER", "GhostBtn")
        btn_folder.clicked.connect(lambda: open_folder_for(json_path or ARTIFACT_DIR, self))
        bottom.addWidget(btn_folder)
        btn_close = make_button("CLOSE", "PrimaryBtn")
        btn_close.clicked.connect(self.accept)
        bottom.addWidget(btn_close)
        root.addLayout(bottom)

    def _build_recovery_table(self, title: str, rows: List[Dict[str, Any]]) -> QWidget:
        card = Card(title, "Eligible = all captures in the denominator (passed + failed + frame-not-found)")
        tbl = QTableWidget(len(rows), 9)
        tbl.setHorizontalHeaderLabels(["Modulation", "Eligible", "Passed", "Failed", "Frame not found", "CRC rate", "Payload exact rate", "Threshold", "Result"])
        tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        tbl.verticalHeader().setVisible(False)
        tbl.setAlternatingRowColors(True)
        for r, row in enumerate(rows):
            tbl.setItem(r, 0, _make_item(row.get("modulation"), T.CYAN, bold=True))
            for c, key in ((1, "total"), (2, "passed"), (3, "failed"), (4, "frame_not_found")):
                tbl.setItem(r, c, _make_item(row.get(key) if row.get(key) is not None else "—", T.TEXT, align=Qt.AlignRight | Qt.AlignVCenter))
            tbl.setItem(r, 5, _make_item(fmt_pct(row.get("crc_rate")), T.TEXT, bold=True, align=Qt.AlignRight | Qt.AlignVCenter))
            tbl.setItem(r, 6, _make_item(fmt_pct(row.get("payload_rate")), T.TEXT_SECONDARY, align=Qt.AlignRight | Qt.AlignVCenter))
            tbl.setItem(r, 7, _make_item(fmt_pct(row.get("threshold", 80)), T.TEXT_SECONDARY, align=Qt.AlignRight | Qt.AlignVCenter))
            ok = row.get("pass")
            txt, color = ("PASS", T.GREEN) if ok else ("FAIL", T.RED)
            tbl.setItem(r, 8, _make_item(txt, color, bold=True, align=Qt.AlignCenter))
        tbl.resizeColumnsToContents()
        tbl.setColumnWidth(0, 110)
        h = tbl.horizontalHeader().height() + 8 + sum(max(28, tbl.rowHeight(r)) for r in range(len(rows)))
        tbl.setFixedHeight(min(max(h, 80), 480))
        card.add_widget(tbl)
        return card

    def _on_capture_double_clicked(self, index: QModelIndex) -> None:
        if not index.isValid() or index.row() >= len(self.captures_model.rows):
            return
        row = self.captures_model.rows[index.row()]
        from .common import TextDetailDialog

        detail = {k: v for k, v in row.items() if k not in {"candidates", "candidate_raw", "raw", "reference", "blind", "frame", "crc_info", "sync", "demod", "pipeline"}}
        extra = {
            "reference": row.get("reference"),
            "candidates_evaluated": len(row.get("candidates") or []),
            "payload_hex": row.get("payload_hex"),
            "reference_payload": row.get("reference_payload"),
            "frame": row.get("frame") or None,
            "crc_info": row.get("crc_info") or None,
            "sync": row.get("sync") or None,
            "demod": row.get("demod") or None,
        }
        payload = {"capture": detail, "pipeline_evidence": extra, "raw_row": row.get("raw")}
        TextDetailDialog(
            f"Capture {row.get('capture_id')} — full record",
            json.dumps(payload, indent=2, ensure_ascii=False, default=str),
            parent=self,
            subtitle="Reference truth is shown here for post-hoc analysis only; the blind inference outputs are stored separately.",
        ).exec()


def build_detailed_results_dialog(r2: Optional[Dict[str, Any]], parent: Optional[QWidget] = None) -> DetailedResultsDialog:
    return DetailedResultsDialog(r2, parent=parent)


# ---------------------------------------------------------------------------
# R2 View
# ---------------------------------------------------------------------------

_STATE_STYLE = {
    "IDLE": T.TEXT_MUTED,
    "RUNNING": T.CYAN,
    "STOPPING": T.AMBER,
    "DONE": T.GREEN,
    "FAILED": T.RED,
    "CANCELLED": T.AMBER,
}


class R2View(QWidget):
    """R2 — Blind Recovery Benchmark tab."""

    data_changed = Signal()       # emitted after a background run / reload so Overview & Evidence can refresh
    refresh_requested = Signal()  # request an upstream full reload

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("MentorPage")
        self._book: Dict[str, Any] = {}
        self._r1: Dict[str, Any] = {}
        self._r2_official: Dict[str, Any] = {}
        self._r2_quick: Dict[str, Any] = {}
        self._display_mode: str = "official"
        self._display_r2: Dict[str, Any] = {}
        self._worker: Optional[R2BenchmarkWorker] = None
        self._demo_worker: Optional[SingleCaptureWorker] = None
        self._run_mode: Optional[str] = None
        self._run_started_at: float = 0.0
        self._prog_started_at: float = 0.0
        self._demo_cases: List[Dict[str, Any]] = []
        self._demo_case: Optional[Dict[str, Any]] = None
        self._demo_blind: Optional[Dict[str, Any]] = None
        self._demo_ref: Optional[Dict[str, Any]] = None
        self._demo_blind_done = False
        self._demo_revealed = False
        self._demo_live_blind = False
        self._demo_live_reveal = False
        self._demo_fallback = False
        self._build_ui()

    # ================================================================== UI
    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.scroll, self.page, self.layout = scroll_page()
        outer.addWidget(self.scroll)

        # ---- Header ----
        self.head_card = Card("R2 — BLIND RECOVERY BENCHMARK", ">=300 impaired captures · 8+ modulations · SNR 0–20 dB · blind classification → sync/demod/CRC → Top-1 vs Top-K")
        self.req_badges: Dict[str, StatusBadge] = {}
        strip = QHBoxLayout()
        strip.setSpacing(7)
        strip.addWidget(QLabel("R2 CHECKLIST:"))
        for rid in ("R2.1", "R2.2", "R2.3", "R2.4"):
            lbl = QLabel(rid)
            lbl.setStyleSheet(f"color: {T.TEXT_SECONDARY}; font-weight: 800; font-size: 11px;")
            strip.addWidget(lbl)
            badge = StatusBadge("NOT TESTED")
            badge.setMinimumWidth(112)
            self.req_badges[rid] = badge
            strip.addWidget(badge)
            strip.addSpacing(5)
        strip.addStretch(1)
        self.head_card.add_layout(strip)
        self.req_note = QLabel("Status source: —")
        self.req_note.setObjectName("Muted")
        self.req_note.setWordWrap(True)
        self.head_card.add_widget(self.req_note)

        self.mode_banner = Banner("Loading R2 results…", kind="info")
        self.mode_banner.add_button("RELOAD ARTIFACTS", "MiniBtn").clicked.connect(self.refresh_requested.emit)
        self.head_card.add_widget(self.mode_banner)

        controls1 = QHBoxLayout()
        controls1.setSpacing(8)
        self.btn_load = make_button("LOAD VERIFIED RESULTS", "PrimaryBtn")
        self.btn_load.setToolTip("Reload the verified official artifact and requirements.json from disk")
        self.btn_load.clicked.connect(self._on_load_verified)
        controls1.addWidget(self.btn_load)
        self.btn_run_official = make_button("RUN BENCHMARK", "RunBtn")
        self.btn_run_official.setToolTip("Run the full official benchmark in a background thread (324 signal + 18 OOD captures, Top-K beam; ~4–8 min on CUDA)")
        self.btn_run_official.clicked.connect(lambda: self._start_run("official"))
        controls1.addWidget(self.btn_run_official)
        self.btn_run_quick = make_button("RUN QUICK DIAGNOSTIC", "WarnBtn")
        self.btn_run_quick.setToolTip("Run the small quick diagnostic (~20–40 s); clearly not official evidence")
        self.btn_run_quick.clicked.connect(lambda: self._start_run("quick"))
        controls1.addWidget(self.btn_run_quick)
        self.btn_stop = make_button("STOP RUN", "DangerBtn")
        self.btn_stop.setToolTip("Cooperatively cancel the running benchmark")
        self.btn_stop.clicked.connect(self._on_stop_run)
        controls1.addWidget(self.btn_stop)
        controls1.addStretch(1)
        self.head_card.add_layout(controls1)

        controls2 = QHBoxLayout()
        controls2.setSpacing(8)
        self.btn_view_details = make_button("VIEW DETAILED RESULTS", "GhostBtn")
        self.btn_view_details.clicked.connect(self._on_view_details)
        controls2.addWidget(self.btn_view_details)
        self.btn_export_json = make_button("EXPORT JSON", "GhostBtn")
        self.btn_export_json.clicked.connect(self._on_export_json)
        controls2.addWidget(self.btn_export_json)
        self.btn_export_csv = make_button("EXPORT CSV", "GhostBtn")
        self.btn_export_csv.clicked.connect(self._on_export_csv)
        controls2.addWidget(self.btn_export_csv)
        self.btn_open_artifacts = make_button("OPEN BENCHMARK ARTIFACTS", "GhostBtn")
        self.btn_open_artifacts.setToolTip("Open outputs/mentor_demo in the OS file browser (JSON, CSV, PNG, dataset)")
        self.btn_open_artifacts.clicked.connect(self._on_open_artifacts)
        controls2.addWidget(self.btn_open_artifacts)
        controls2.addStretch(1)
        self.head_card.add_layout(controls2)
        self.layout.addWidget(self.head_card)

        # ---- Run progress ----
        self.progress_frame = QFrame()
        self.progress_frame.setObjectName("InnerCard")
        pl = QVBoxLayout(self.progress_frame)
        pl.setContentsMargins(12, 9, 12, 10)
        pl.setSpacing(6)
        prow = QHBoxLayout()
        prow.setSpacing(8)
        plbl = QLabel("BENCHMARK RUN PROGRESS")
        plbl.setStyleSheet(f"color: {T.CYAN}; font-size: 11px; font-weight: 800; letter-spacing: 1px;")
        prow.addWidget(plbl)
        self.prog_state = QLabel("IDLE")
        self.prog_state.setStyleSheet(self._state_style("IDLE"))
        prow.addWidget(self.prog_state)
        self.prog_phase = QLabel("no background run in this session")
        self.prog_phase.setObjectName("Muted")
        prow.addWidget(self.prog_phase)
        prow.addStretch(1)
        pl.addLayout(prow)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("IDLE")
        pl.addWidget(self.progress_bar)
        mrow = QHBoxLayout()
        mrow.setSpacing(18)
        self.prog_completed = QLabel("completed: — / —")
        self.prog_current = QLabel("current: —")
        self.prog_elapsed = QLabel("elapsed: —")
        self.prog_eta = QLabel("eta: —")
        self.prog_failed = QLabel("failed: —")
        for lbl in (self.prog_completed, self.prog_current, self.prog_elapsed, self.prog_eta, self.prog_failed):
            lbl.setStyleSheet(f"color: {T.TEXT_SECONDARY}; font-size: 11px; font-family: 'Consolas', monospace;")
            mrow.addWidget(lbl)
        mrow.addStretch(1)
        pl.addLayout(mrow)
        self.prog_message = QLabel("Load verified results or start a background run. The official run takes ~4–8 min; quick diagnostic ~20–40 s.")
        self.prog_message.setWordWrap(True)
        self.prog_message.setStyleSheet(f"color: {T.TEXT_MUTED}; font-size: 11px;")
        pl.addWidget(self.prog_message)
        self.layout.addWidget(self.progress_frame)

        # ---- Dataset configuration ----
        self.dataset_card = Card()
        self.dataset_badge = StatusBadge("NOT TESTED")
        self.dataset_card.set_title("DATASET CONFIGURATION", "Reproducible impaired captures · fixed seed · independent payloads · separated ground truth", right_widget=self.dataset_badge)
        self.dataset_tiles: Dict[str, StatTile] = {}
        dtiles = QHBoxLayout()
        dtiles.setSpacing(8)
        for key, label, accent in [
            ("captures", "CAPTURES (TOTAL)", T.CYAN),
            ("signal", "SIGNAL CAPTURES", T.CYAN),
            ("ood", "OOD / NOISE", T.TEXT_SECONDARY),
            ("mods", "MODULATIONS", T.VIOLET),
            ("snr", "SNR RANGE", T.AMBER),
            ("seed", "FIXED SEED", T.GREEN),
        ]:
            tile = StatTile(label, "—", "", accent=accent)
            self.dataset_tiles[key] = tile
            dtiles.addWidget(tile)
        self.dataset_card.add_layout(dtiles)
        self.dataset_grid = KeyValueGrid([], columns=2)
        self.dataset_card.add_widget(self.dataset_grid)
        self.distribution_table = QTableWidget(0, 1)
        self.distribution_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.distribution_table.verticalHeader().setVisible(False)
        self.distribution_table.setAlternatingRowColors(True)
        self.distribution_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.distribution_table.setVisible(False)
        self.dataset_card.add_widget(self.distribution_table)
        self.layout.addWidget(self.dataset_card)

        # ---- Model evaluation ----
        self.model_card = Card()
        self.model_badge = StatusBadge("NOT TESTED")
        self.model_card.set_title("MODEL EVALUATION — BLIND CLASSIFICATION", "Current checkpoints · blind inference · Top-1 accuracy at SNR ≥ 10 dB (target ≥ 90%)", right_widget=self.model_badge)
        self.acc_tiles: Dict[str, StatTile] = {}
        atiles = QHBoxLayout()
        atiles.setSpacing(8)
        for key, label, accent in [
            ("fusion10", "FUSION @ SNR ≥ 10 dB", T.GREEN),
            ("id10", "1D RESNET @ ≥ 10 dB", T.CYAN),
            ("cnn10", "2D CNN @ ≥ 10 dB", T.VIOLET),
            ("overall", "TOP-1 OVERALL", T.CYAN),
            ("top3", "TOP-3 OVERALL", T.TEXT_SECONDARY),
            ("f1", "MACRO F1 (FUSION)", T.TEXT_SECONDARY),
        ]:
            tile = StatTile(label, "—", "", accent=accent)
            self.acc_tiles[key] = tile
            atiles.addWidget(tile)
        self.model_card.add_layout(atiles)
        self.acc10_banner = Banner("Accuracy at SNR ≥ 10 dB not yet measured.", kind="warn")
        self.model_card.add_widget(self.acc10_banner)
        pm_row = QHBoxLayout()
        pm_row.setSpacing(10)
        self.per_mod_card = Card("PER-MODULATION CLASSIFICATION ACCURACY", "Top-1 accuracy by modulation across all SNR levels")
        self.per_mod_table = QTableWidget(0, 5)
        self.per_mod_table.setHorizontalHeaderLabels(["Modulation", "N", "Fusion Top-1", "1D ResNet Top-1", "2D CNN Top-1"])
        self.per_mod_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.per_mod_table.verticalHeader().setVisible(False)
        self.per_mod_table.setAlternatingRowColors(True)
        self.per_mod_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.per_mod_card.add_widget(self.per_mod_table)
        pm_row.addWidget(self.per_mod_card, 1)
        self.model_card.add_layout(pm_row)
        self.layout.addWidget(self.model_card)

        # ---- Accuracy vs SNR + confusion matrix ----
        self.acc_chart_card = Card("ACCURACY vs SNR & CONFUSION MATRIX", "All models · target line 90% · SNR ≥ 10 dB region shaded · confusion matrix from blind classification")
        chart_btns = QHBoxLayout()
        chart_btns.setSpacing(6)
        chart_btns.addStretch(1)
        self.btn_acc_png = make_button("OPEN ACCURACY PNG", "MiniBtn")
        self.btn_acc_png.clicked.connect(lambda: self._open_artifact_key("png_accuracy_vs_snr", "r2_accuracy_vs_snr.png"))
        chart_btns.addWidget(self.btn_acc_png)
        self.btn_conf_png = make_button("OPEN CONFUSION PNG", "MiniBtn")
        self.btn_conf_png.clicked.connect(lambda: self._open_artifact_key("png_confusion_matrix", "r2_confusion_matrix.png"))
        chart_btns.addWidget(self.btn_conf_png)
        self.acc_chart_card.add_layout(chart_btns)
        charts_row = QHBoxLayout()
        charts_row.setSpacing(10)
        self.acc_chart = LineChart(
            "ACCURACY vs SNR — blind classification",
            "1D ResNet · 2D CNN · Fusion · target 90% · SNR ≥ 10 dB region",
            height=370, x_label="SNR (dB)", y_label="Top-1 accuracy (%)", y_min=0.0, y_max=100.0,
        )
        self.confusion_chart = ConfusionMatrixChart("CONFUSION MATRIX — blind classification", "rows = reference · columns = predicted · counts (row %)", height=430)
        charts_row.addWidget(self.acc_chart, 6)
        charts_row.addWidget(self.confusion_chart, 5)
        self.acc_chart_card.add_layout(charts_row)
        self.acc_chart_note = QLabel("Awaiting verified classification data.")
        self.acc_chart_note.setObjectName("Muted")
        self.acc_chart_note.setWordWrap(True)
        self.acc_chart_card.add_widget(self.acc_chart_note)
        self.layout.addWidget(self.acc_chart_card)

        # ---- Per-modulation recovery ----
        self.recovery_card = Card()
        self.recovery_badge = StatusBadge("NOT TESTED")
        self.recovery_card.set_title("PER-MODULATION RECOVERY — END-TO-END CRC PASS", "Actual sync → demod → frame → CRC-16 path · SNR ≥ 12 dB · target ≥ 80% per modulation · all eligible captures in denominator", right_widget=self.recovery_badge)
        self.recovery_banner = Banner("Recovery results not yet loaded.", kind="warn")
        self.recovery_card.add_widget(self.recovery_banner)
        self.recovery_table = QTableWidget(0, 9)
        self.recovery_table.setHorizontalHeaderLabels(["Modulation", "Eligible (total)", "Passed", "Failed", "Frame not found", "CRC rate", "Payload exact rate", "Threshold", "PASS / FAIL"])
        self.recovery_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.recovery_table.verticalHeader().setVisible(False)
        self.recovery_table.setAlternatingRowColors(True)
        self.recovery_table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.recovery_table.setMinimumHeight(90)
        self.recovery_card.add_widget(self.recovery_table)
        self.recovery_fp_grid = KeyValueGrid([], columns=2)
        self.recovery_card.add_widget(self.recovery_fp_grid)
        rcharts = QHBoxLayout()
        rcharts.setSpacing(10)
        self.crc_bar = GroupedBarChart(
            "PER-MODULATION CRC PASS RATE @ SNR ≥ 12 dB",
            "CRC pass vs payload exact · target 80% line",
            height=340, y_label="Rate (%)", y_max=100.0,
            target={"value": 80.0, "label": "Target 80%", "color": T.AMBER},
        )
        self.crc_line = LineChart(
            "CRC PASS RATE vs SNR",
            "Primary recovery path · target 80% line",
            height=340, x_label="SNR (dB)", y_label="Rate (%)", y_min=0.0, y_max=100.0,
        )
        rcharts.addWidget(self.crc_bar, 1)
        rcharts.addWidget(self.crc_line, 1)
        self.recovery_card.add_layout(rcharts)
        rbtns = QHBoxLayout()
        rbtns.setSpacing(6)
        self.recovery_note = QLabel("Awaiting recovery data.")
        self.recovery_note.setObjectName("Muted")
        self.recovery_note.setWordWrap(True)
        rbtns.addWidget(self.recovery_note, 1)
        self.btn_permod_png = make_button("OPEN PER-MOD CRC PNG", "MiniBtn")
        self.btn_permod_png.clicked.connect(lambda: self._open_artifact_key("png_per_mod_crc", "r2_per_mod_crc_snr_ge_12.png"))
        rbtns.addWidget(self.btn_permod_png)
        self.btn_crc_png = make_button("OPEN CRC-vs-SNR PNG", "MiniBtn")
        self.btn_crc_png.clicked.connect(lambda: self._open_artifact_key("png_crc_vs_snr", "r2_crc_vs_snr.png"))
        rbtns.addWidget(self.btn_crc_png)
        self.recovery_card.add_layout(rbtns)
        self.layout.addWidget(self.recovery_card)

        # ---- Top-1 vs Top-K ----
        self.topk_card = Card()
        self.topk_badge = StatusBadge("NOT TESTED")
        self.topk_card.set_title("TOP-1 vs TOP-K CANDIDATE RECOVERY", "Controlled comparison on identical captures · same checkpoints/preprocessing · actual CRC + payload evidence · improvement reported honestly", right_widget=self.topk_badge)
        self.topk_banner = Banner("Top-1 vs Top-K comparison not yet loaded.", kind="warn")
        self.topk_card.add_widget(self.topk_banner)
        self.topk_tiles: Dict[str, StatTile] = {}
        ktiles = QHBoxLayout()
        ktiles.setSpacing(8)
        for key, label, accent in [
            ("top1", "TOP-1 ONLY CRC", T.TEXT_SECONDARY),
            ("topk", "TOP-K BEAM CRC", T.CYAN),
            ("delta", "IMPROVEMENT", T.GREEN),
            ("rel", "RELATIVE", T.GREEN),
            ("payload", "PAYLOAD EXACT (T1 → TK)", T.CYAN),
            ("k", "BEAM K", T.VIOLET),
        ]:
            tile = StatTile(label, "—", "", accent=accent)
            self.topk_tiles[key] = tile
            ktiles.addWidget(tile)
        self.topk_card.add_layout(ktiles)
        self.topk_info_grid = KeyValueGrid([], columns=3)
        self.topk_card.add_widget(self.topk_info_grid)
        self.topk_table = QTableWidget(0, 6)
        self.topk_table.setHorizontalHeaderLabels(["Modulation", "Top-1 CRC", "Top-K CRC", "Δ (pp)", "Top-1 payload", "Top-K payload"])
        self.topk_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.topk_table.verticalHeader().setVisible(False)
        self.topk_table.setAlternatingRowColors(True)
        self.topk_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.topk_card.add_widget(self.topk_table)
        tcharts = QHBoxLayout()
        tcharts.setSpacing(10)
        self.topk_overall_chart = GroupedBarChart(
            "TOP-1 ONLY vs TOP-K BEAM — OVERALL CRC @ SNR ≥ 12 dB",
            "Actual measured CRC-pass rate and exact-payload rate",
            height=320, y_label="Rate (%)", y_max=100.0,
            target={"value": 80.0, "label": "Target 80%", "color": T.AMBER},
        )
        self.topk_mod_chart = GroupedBarChart(
            "TOP-1 vs TOP-K — CRC PASS RATE BY MODULATION @ SNR ≥ 12 dB",
            "Top-1 only vs Top-K beam · target 80% line",
            height=320, y_label="Rate (%)", y_max=100.0,
            target={"value": 80.0, "label": "Target 80%", "color": T.AMBER},
        )
        tcharts.addWidget(self.topk_overall_chart, 4)
        tcharts.addWidget(self.topk_mod_chart, 6)
        self.topk_card.add_layout(tcharts)
        tbtns = QHBoxLayout()
        tbtns.setSpacing(6)
        self.topk_note = QLabel("Awaiting Top-1 vs Top-K comparison.")
        self.topk_note.setObjectName("Muted")
        self.topk_note.setWordWrap(True)
        tbtns.addWidget(self.topk_note, 1)
        self.btn_topk_png = make_button("OPEN TOP-K OVERALL PNG", "MiniBtn")
        self.btn_topk_png.clicked.connect(lambda: self._open_artifact_key("png_topk_overall", "r2_topk_overall.png"))
        tbtns.addWidget(self.btn_topk_png)
        self.btn_topk_mod_png = make_button("OPEN TOP-K PER-MOD PNG", "MiniBtn")
        self.btn_topk_mod_png.clicked.connect(lambda: self._open_artifact_key("png_topk_per_mod", "r2_topk_per_mod.png"))
        tbtns.addWidget(self.btn_topk_mod_png)
        self.topk_card.add_layout(tbtns)
        self.layout.addWidget(self.topk_card)

        # ---- Detailed captures ----
        self.captures_card = Card("DETAILED CAPTURE RESULTS", "Per-capture blind predictions, CRC/payload outcomes and Top-K evidence · double-click a row for the full record")
        cap_top = QHBoxLayout()
        cap_top.setSpacing(8)
        self.captures_count_label = QLabel("0 capture rows")
        self.captures_count_label.setObjectName("Muted")
        cap_top.addWidget(self.captures_count_label, 1)
        self.btn_view_details2 = make_button("VIEW DETAILED RESULTS", "MiniBtn")
        self.btn_view_details2.clicked.connect(self._on_view_details)
        cap_top.addWidget(self.btn_view_details2)
        self.captures_card.add_layout(cap_top)
        self.captures_model = CaptureTableModel([], self)
        self.captures_view = QTableView()
        self.captures_view.setModel(self.captures_model)
        self.captures_view.setAlternatingRowColors(True)
        self.captures_view.setSelectionBehavior(QTableView.SelectRows)
        self.captures_view.setEditTriggers(QTableView.NoEditTriggers)
        self.captures_view.verticalHeader().setVisible(False)
        self.captures_view.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.captures_view.setMinimumHeight(280)
        self.captures_view.setMaximumHeight(360)
        self.captures_view.setColumnWidth(0, 125)
        self.captures_view.setColumnWidth(15, 240)
        self.captures_view.doubleClicked.connect(self._on_capture_row_activated)
        self.captures_card.add_widget(self.captures_view)
        self.captures_empty_banner = Banner("No per-capture rows available yet — run the benchmark or load the verified artifact.", kind="warn")
        self.captures_card.add_widget(self.captures_empty_banner)
        self.layout.addWidget(self.captures_card)

        # ---- Single-capture recovery demo ----
        self.demo_card = Card("SINGLE-CAPTURE RECOVERY DEMO — BLIND ANALYSIS", "Select an anonymous capture → run blind analysis → inspect predictions, candidate evidence, sync/demod, frame/CRC → reveal reference separately")
        self.demo_intro = QLabel(
            "Blind analysis shows only anonymous capture inputs and the inference/recovery evidence recorded by the benchmark. "
            "The reference modulation/SNR/payload is held back and revealed only when you press REVEAL REFERENCE RESULT."
        )
        self.demo_intro.setWordWrap(True)
        self.demo_intro.setObjectName("Secondary")
        self.demo_card.add_widget(self.demo_intro)
        case_row = QHBoxLayout()
        case_row.setSpacing(8)
        clbl = QLabel("ANONYMOUS CAPTURE")
        clbl.setStyleSheet(f"color: {T.TEXT_MUTED}; font-size: 10px; font-weight: 800; letter-spacing: 1px;")
        case_row.addWidget(clbl)
        self.case_combo = QComboBox()
        self.case_combo.setMinimumWidth(330)
        self.case_combo.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.case_combo.currentIndexChanged.connect(self._on_case_changed)
        case_row.addWidget(self.case_combo, 1)
        self.btn_success_case = make_button("LOAD SUCCESS CASE", "MiniBtn")
        self.btn_success_case.setToolTip("Select the curated verified-success capture and run blind analysis")
        self.btn_success_case.clicked.connect(lambda: self._load_demo_case("success"))
        case_row.addWidget(self.btn_success_case)
        self.btn_difficult_case = make_button("LOAD DIFFICULT CASE", "WarnBtn")
        self.btn_difficult_case.setToolTip("Select the curated difficult/failed capture and run blind analysis")
        self.btn_difficult_case.clicked.connect(lambda: self._load_demo_case("difficult"))
        case_row.addWidget(self.btn_difficult_case)
        self.demo_card.add_layout(case_row)

        action_row = QHBoxLayout()
        action_row.setSpacing(8)
        self.btn_run_blind = make_button("RUN BLIND ANALYSIS", "RunBtn")
        self.btn_run_blind.setToolTip("Run the blind analysis stage for the selected anonymous capture (reference remains hidden)")
        self.btn_run_blind.clicked.connect(self._run_blind_analysis)
        action_row.addWidget(self.btn_run_blind)
        self.btn_reveal = make_button("REVEAL REFERENCE RESULT", "WarnBtn")
        self.btn_reveal.setToolTip("Reveal the held-out reference and compare predicted vs reference modulation and payload")
        self.btn_reveal.clicked.connect(self._reveal_reference)
        action_row.addWidget(self.btn_reveal)
        self.btn_reset_demo = make_button("RESET DEMO", "GhostBtn")
        self.btn_reset_demo.setToolTip("Hide the reference again and clear the blind analysis panels")
        self.btn_reset_demo.clicked.connect(lambda: self._reset_demo("Demo reset — reference hidden again. Press RUN BLIND ANALYSIS to continue."))
        action_row.addWidget(self.btn_reset_demo)
        action_row.addStretch(1)
        self.demo_card.add_layout(action_row)

        self.demo_status_banner = Banner("Select an anonymous capture and press RUN BLIND ANALYSIS. Reference truth stays hidden until REVEAL.", kind="info")
        self.demo_card.add_widget(self.demo_status_banner)
        self.demo_prov_note = QLabel("Provenance: —")
        self.demo_prov_note.setObjectName("Muted")
        self.demo_prov_note.setWordWrap(True)
        self.demo_card.add_widget(self.demo_prov_note)

        demo_cols = QHBoxLayout()
        demo_cols.setSpacing(10)
        left_col = QVBoxLayout()
        left_col.setSpacing(10)
        self.demo_pred_card = Card("BLIND PREDICTIONS — NO REFERENCE USED", "Model outputs and symbol-rate estimate produced before any reference reveal")
        self.demo_pred_grid = KeyValueGrid([], columns=2)
        self.demo_pred_card.add_widget(self.demo_pred_grid)
        self.demo_top3_label = QLabel("Top-3: —")
        self.demo_top3_label.setWordWrap(True)
        self.demo_top3_label.setStyleSheet(f"color: {T.TEXT_SECONDARY}; font-size: 11px;")
        self.demo_pred_card.add_widget(self.demo_top3_label)
        left_col.addWidget(self.demo_pred_card)

        self.demo_cand_card = Card("CANDIDATE EVIDENCE — EVALUATED TOP-K BEAM", "Every evaluated candidate: sync/demod/CRC outcome, selection and rejection reason")
        self.demo_cand_table = QTableWidget(0, 9)
        self.demo_cand_table.setHorizontalHeaderLabels(["Rank", "Modulation", "Symbol rate", "Sync", "Demod", "CRC", "Payload", "Selected", "Reason / evidence"])
        self.demo_cand_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.demo_cand_table.verticalHeader().setVisible(False)
        self.demo_cand_table.setAlternatingRowColors(True)
        self.demo_cand_table.horizontalHeader().setSectionResizeMode(QHeaderView.Interactive)
        self.demo_cand_table.setMinimumHeight(110)
        self.demo_cand_card.add_widget(self.demo_cand_table)
        self.demo_candidates_note = QLabel("No candidate evidence loaded.")
        self.demo_candidates_note.setObjectName("Muted")
        self.demo_candidates_note.setWordWrap(True)
        self.demo_cand_card.add_widget(self.demo_candidates_note)
        left_col.addWidget(self.demo_cand_card)
        demo_cols.addLayout(left_col, 6)

        right_col = QVBoxLayout()
        right_col.setSpacing(10)
        self.demo_pipeline_card = Card("SYNC / DEMOD / FRAME / CRC — BLIND RECOVERY PIPELINE", "Evidence from the selected Top-K candidate and ASTRA sync → demod → CRC path")
        self.demo_pipeline_grid = KeyValueGrid([], columns=2)
        self.demo_pipeline_card.add_widget(self.demo_pipeline_grid)
        right_col.addWidget(self.demo_pipeline_card)

        self.demo_ref_card = Card()
        self.demo_ref_badge = StatusBadge("NOT TESTED")
        self.demo_ref_badge.set_status("NOT TESTED", text="○ HIDDEN UNTIL REVEAL")
        self.demo_ref_card.set_title("REFERENCE RESULT — HELD OUT UNTIL REVEAL", "Ground truth is revealed only after blind analysis and compared against the blind prediction", right_widget=self.demo_ref_badge)
        self.demo_ref_hint = QLabel("Run blind analysis first. The reference modulation, SNR and payload remain hidden until you press REVEAL REFERENCE RESULT.")
        self.demo_ref_hint.setWordWrap(True)
        self.demo_ref_hint.setStyleSheet(f"color: {T.AMBER}; font-size: 11px;")
        self.demo_ref_card.add_widget(self.demo_ref_hint)
        self.demo_ref_grid = KeyValueGrid([], columns=2)
        self.demo_ref_grid.setVisible(False)
        self.demo_ref_card.add_widget(self.demo_ref_grid)
        self.demo_compare_label = QLabel("PREDICTED vs REFERENCE COMPARISON")
        self.demo_compare_label.setStyleSheet(f"color: {T.TEXT_MUTED}; font-size: 10px; font-weight: 800; letter-spacing: 1px;")
        self.demo_compare_label.setVisible(False)
        self.demo_ref_card.add_widget(self.demo_compare_label)
        self.demo_compare_grid = KeyValueGrid([], columns=1)
        self.demo_compare_grid.setVisible(False)
        self.demo_ref_card.add_widget(self.demo_compare_grid)
        right_col.addWidget(self.demo_ref_card)
        right_col.addStretch(1)
        demo_cols.addLayout(right_col, 5)
        self.demo_card.add_layout(demo_cols)
        self.layout.addWidget(self.demo_card)

        # ---- Provenance ----
        self.prov_card = Card("BENCHMARK PROVENANCE", "Run ID · git commit · seed · dataset/config hashes · checkpoints · environment · hardware · limitations")
        self.prov_banner = Banner("No R2 artifact loaded yet.", kind="warn")
        self.prov_card.add_widget(self.prov_banner)
        self.prov_grid = KeyValueGrid([], columns=2)
        self.prov_card.add_widget(self.prov_grid)
        self.prov_ckpt_label = QLabel("CHECKPOINTS & SHA-256")
        self.prov_ckpt_label.setStyleSheet(f"color: {T.TEXT_MUTED}; font-size: 10px; font-weight: 800; letter-spacing: 1px;")
        self.prov_card.add_widget(self.prov_ckpt_label)
        self.prov_ckpt_table = QTableWidget(0, 3)
        self.prov_ckpt_table.setHorizontalHeaderLabels(["Checkpoint component", "Path", "SHA-256"])
        self.prov_ckpt_table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.prov_ckpt_table.verticalHeader().setVisible(False)
        self.prov_ckpt_table.setAlternatingRowColors(True)
        self.prov_ckpt_table.setWordWrap(True)
        self.prov_ckpt_table.setMinimumHeight(90)
        self.prov_card.add_widget(self.prov_ckpt_table)
        self.prov_artifacts_label = QLabel("BENCHMARK ARTIFACTS ON DISK")
        self.prov_artifacts_label.setStyleSheet(f"color: {T.TEXT_MUTED}; font-size: 10px; font-weight: 800; letter-spacing: 1px;")
        self.prov_card.add_widget(self.prov_artifacts_label)
        self.prov_artifacts_grid = QGridLayout()
        self.prov_artifacts_grid.setHorizontalSpacing(8)
        self.prov_artifacts_grid.setVerticalSpacing(4)
        self.prov_card.add_layout(self.prov_artifacts_grid)
        self.limitations_label = QLabel("")
        self.limitations_label.setWordWrap(True)
        self.limitations_label.setStyleSheet(f"color: {T.AMBER}; font-size: 11px;")
        self.prov_card.add_widget(self.limitations_label)
        pbtn = QHBoxLayout()
        pbtn.setSpacing(8)
        pbtn.addStretch(1)
        self.btn_prov_json = make_button("OPEN OFFICIAL ARTIFACT JSON", "GhostBtn")
        self.btn_prov_json.clicked.connect(lambda: self._open_artifact_key("json", R2_ARTIFACT_NAME))
        pbtn.addWidget(self.btn_prov_json)
        self.btn_prov_folder = make_button("OPEN ARTIFACT FOLDER", "GhostBtn")
        self.btn_prov_folder.clicked.connect(lambda: open_folder_for(ARTIFACT_DIR, self))
        pbtn.addWidget(self.btn_prov_folder)
        self.prov_card.add_layout(pbtn)
        self.layout.addWidget(self.prov_card)
        self.layout.addStretch(1)

        self._update_controls()

    @staticmethod
    def _state_style(state: str) -> str:
        color = _STATE_STYLE.get(str(state).upper(), T.TEXT_MUTED)
        return (
            f"QLabel {{ color: {color}; background-color: {color}1a; border: 1px solid {color}; "
            f"border-radius: 9px; padding: 2px 10px; font-weight: 800; font-size: 10px; letter-spacing: 0.5px; }}"
        )

    # ================================================================ data
    def set_data(self, book: Dict[str, Any], r2: Optional[Dict[str, Any]] = None,
                 r1: Optional[Dict[str, Any]] = None) -> None:
        self._book = book or {}
        self._r1 = r1 if r1 is not None else {}
        self._r2_official = r2 if r2 is not None else load_r2()
        self._r2_quick = load_r2_quick()
        # Preserve an explicitly selected quick diagnostic only while it exists
        if self._display_mode == "quick" and self._r2_quick.get("present"):
            self._display_r2 = self._r2_quick
        else:
            self._display_mode = "official"
            self._display_r2 = self._r2_official
        self._render(reset_demo=True)

    def reload_from_disk(self, display: Optional[str] = None) -> None:
        if display in {"official", "quick"}:
            self._display_mode = display
        self._book = load_requirements()
        self._r1 = load_r1()
        self._r2_official = load_r2()
        self._r2_quick = load_r2_quick()
        if self._display_mode == "quick" and self._r2_quick.get("present"):
            self._display_r2 = self._r2_quick
        else:
            self._display_mode = "official"
            self._display_r2 = self._r2_official
        self._render(reset_demo=True)

    def _display_source_label(self) -> str:
        r2 = self._display_r2
        if r2.get("is_quick"):
            return f"QUICK DIAGNOSTIC artifact {relpath(r2.get('path'))}"
        return f"official artifact {relpath(r2.get('path'))}"

    def _render(self, reset_demo: bool = False) -> None:
        self._render_header()
        self._render_dataset()
        self._render_model_eval()
        self._render_accuracy_charts()
        self._render_recovery()
        self._render_topk()
        self._render_captures()
        self._render_demo(reset=reset_demo)
        self._render_provenance()
        self._update_controls()

    # ---------------------------------------------------------------- header
    def _statuses(self) -> Dict[str, str]:
        by_id = self._book.get("by_id") or {}
        if self._book.get("source") == "requirements.json":
            return {rid: normalize_status((by_id.get(rid) or {}).get("status")) for rid in ("R2.1", "R2.2", "R2.3", "R2.4")}
        official = self._r2_official if self._r2_official.get("present") else self._display_r2
        return r2_derived_statuses(official)

    def _render_header(self) -> None:
        r2 = self._display_r2
        present = bool(r2.get("present"))
        is_quick = bool(r2.get("is_quick"))
        official_present = bool(self._r2_official.get("present"))
        for rid, badge in self.req_badges.items():
            badge.set_status(self._statuses().get(rid, "NOT TESTED"))
        req_source = self._book.get("source")
        req_generated = self._book.get("generated_utc")
        r2_generated = r2.get("generated_at_utc") or (self._r2_official or {}).get("generated_at_utc")
        stale_note = ""
        if req_source == "requirements.json" and req_generated and r2_generated:
            try:
                from datetime import datetime as _dt

                def _parse(s):
                    return _dt.fromisoformat(str(s).replace("Z", "+00:00"))

                if _parse(r2_generated) > _parse(req_generated):
                    stale_note = " requirements.json predates the displayed R2 artifact; status badges will update once it is regenerated."
            except Exception:
                pass
        if req_source == "requirements.json":
            self.req_note.setText(
                "Status source: outputs/mentor_demo/requirements.json (authoritative; R2.1 dataset · R2.2 accuracy · R2.3 CRC · R2.4 Top-K)."
                + (" Showing quick diagnostic data — badges still reflect official requirements.json." if is_quick else "")
                + stale_note
            )
        else:
            self.req_note.setText(
                "requirements.json not generated yet — R2 statuses are derived conservatively from the measured artifact (never fabricated)."
                + stale_note
            )
        if not present:
            self.mode_banner.set_kind("warn")
            self.mode_banner.set_text(
                "NO VERIFIED R2 RESULTS YET — outputs/mentor_demo/r2_benchmark_official.json is not on disk. "
                "All panels below show honest NOT TESTED / NO DATA placeholders. Use RUN BENCHMARK (official) or RUN QUICK DIAGNOSTIC, or LOAD VERIFIED RESULTS once the artifact exists."
            )
        elif is_quick:
            self.mode_banner.set_kind("warn")
            self.mode_banner.set_text(
                f"QUICK DIAGNOSTIC — NOT OFFICIAL EVIDENCE. Displaying {relpath(r2.get('path'))} (small subset, ~20–40 s). "
                "It is for smoke-checking the pipeline only and does NOT replace official evidence; requirement badges reflect official requirements.json "
                f"{'(official artifact present)' if official_present else '(official artifact NOT yet present)'}. Use RUN BENCHMARK or LOAD VERIFIED RESULTS for official data."
            )
        else:
            self.mode_banner.set_kind("ok")
            self.mode_banner.set_text(
                f"OFFICIAL EVIDENCE — {relpath(r2.get('path'))} · run {r2.get('run_id') or '—'} · mode {str(r2.get('mode') or 'official').upper()} · "
                f"generated {fmt_timestamp(r2.get('generated_at_utc'))}. All results below are loaded from this verified artifact."
            )

    # --------------------------------------------------------------- dataset
    def _render_dataset(self) -> None:
        r2 = self._display_r2
        ds = r2.get("dataset", {}) if r2.get("present") else {}
        self.dataset_badge.set_status(self._statuses().get("R2.1", "NOT TESTED"))
        if not r2.get("present") or not ds:
            for tile in self.dataset_tiles.values():
                tile.set_value("—", "")
            self.dataset_grid.set_items([
                ("Dataset", "NOT TESTED — no verified R2 artifact loaded"),
                ("Expected artifact", relpath(ARTIFACT_DIR / R2_ARTIFACT_NAME)),
            ])
            self.distribution_table.setVisible(False)
            return
        mods = ds.get("modulations") if isinstance(ds.get("modulations"), list) else []
        snrs = ds.get("snr_levels") if isinstance(ds.get("snr_levels"), list) else []
        snr_nums = [float(x) for x in snrs if isinstance(x, (int, float))] if snrs else []
        total = ds.get("total_captures") or ds.get("n_captures") or len(r2.get("captures") or [])
        signal_n = ds.get("n_signal_captures")
        ood_n = ds.get("n_ood_captures")
        self.dataset_tiles["captures"].set_value(fmt_int(total), "all benchmark captures")
        self.dataset_tiles["signal"].set_value(fmt_int(signal_n) if signal_n is not None else "—", "labelled signal captures")
        self.dataset_tiles["ood"].set_value(fmt_int(ood_n) if ood_n is not None else "—", "noise / OOD controls")
        self.dataset_tiles["mods"].set_value(str(len(mods)) if mods else "—", ", ".join(str(m) for m in mods[:4]) + ("…" if len(mods) > 4 else "") if mods else "modulations")
        self.dataset_tiles["snr"].set_value(f"{snr_nums[0]:g}–{snr_nums[-1]:g} dB" if snr_nums else "—", f"levels: {', '.join(f'{x:g}' for x in snr_nums)}" if snr_nums else "SNR levels")
        self.dataset_tiles["seed"].set_value(str(ds.get("seed")) if ds.get("seed") is not None else "—", "fixed seed")
        elig = ds.get("eligibility")
        elig_txt = "—"
        if isinstance(elig, dict):
            parts = []
            if elig.get("rule"):
                parts.append(str(elig["rule"]))
            if elig.get("registry_discrepancy"):
                parts.append("registry discrepancy: " + str(elig.get("registry_discrepancy")))
            if elig.get("excluded"):
                parts.append("excluded: " + str(elig.get("excluded")))
            elig_txt = " · ".join(parts[:3]) if parts else "—"
        teo = ds.get("train_eval_overlap") if isinstance(ds.get("train_eval_overlap"), dict) else {}
        teo_txt = "—"
        if teo:
            teo_txt = f"verified={teo.get('verified')} · overlap={teo.get('overlap_count')} · method={teo.get('method') or '—'}"
        sps_dist = ds.get("sps_distribution") if isinstance(ds.get("sps_distribution"), dict) else {}
        if sps_dist:
            sps_vals = ds.get("sps_values") or sorted(sps_dist.keys(), key=lambda x: float(x))
            sps_txt = ", ".join(str(x) for x in sps_vals) + " · " + ", ".join(f"{k}:{v}" for k, v in sps_dist.items())
        else:
            sps_txt = ", ".join(str(x) for x in (ds.get("sps_values") or [])) or "—"
        self.dataset_grid.set_items([
            ("Dataset name", ds.get("name") or "—"),
            ("Generator", ds.get("generator") or "—"),
            ("Captures: total / signal / OOD", f"{fmt_int(total)} / {fmt_int(signal_n) if signal_n is not None else '—'} / {fmt_int(ood_n) if ood_n is not None else '—'}"),
            ("Modulations", ", ".join(str(m) for m in mods) if mods else "—"),
            ("SNR levels (dB)", ", ".join(f"{x:g}" for x in snr_nums) if snr_nums else "—"),
            ("Capture length / sample rate", f"{fmt_int(ds.get('capture_length_samples'))} samples @ {fmt_hz(ds.get('sample_rate_hz'))}" if ds.get("capture_length_samples") is not None else "—"),
            ("SPS values / distribution", sps_txt),
            ("Independent payloads", str(ds.get("independent_payloads")) if ds.get("independent_payloads") is not None else "—"),
            ("Duplicate captures", str(ds.get("duplicate_capture_count")) if ds.get("duplicate_capture_count") is not None else "—"),
            ("Train / eval overlap", teo_txt),
            ("Ground truth separated", str(ds.get("ground_truth_separated")) if ds.get("ground_truth_separated") is not None else "—"),
            ("Dataset hash", str(ds.get("hash") or "—")),
            ("Blind manifest", str(ds.get("blind_manifest_path") or "—")),
            ("Ground-truth file", str(ds.get("ground_truth_path") or "—")),
            ("Dataset manifest", str(ds.get("dataset_manifest_path") or "—")),
            ("Captures directory", str(ds.get("captures_dir") or "—")),
            ("Eligibility rule", elig_txt),
            ("Modulation counts", str(ds.get("modulation_distribution"))[:160] if ds.get("modulation_distribution") else "—"),
        ])
        # Distribution matrix (mod x SNR) from artifact or captures
        matrix = ds.get("modulation_snr_matrix")
        per_cell = ds.get("per_cell")
        mods_list = [str(m) for m in mods] if mods else []
        snrs_list = [f"{float(x):g}" for x in (snrs or [])]
        counts: Dict[str, Dict[str, int]] = {}
        if isinstance(matrix, dict) and matrix:
            for mod, row in matrix.items():
                if isinstance(row, dict):
                    counts[str(mod)] = {str(k).replace("db", "").strip(): int(v) if isinstance(v, (int, float)) else 0 for k, v in row.items()}
        elif isinstance(per_cell, dict) and per_cell:
            for mod, row in per_cell.items():
                if isinstance(row, dict):
                    counts[str(mod)] = {str(k): int(v) if isinstance(v, (int, float)) else 0 for k, v in row.items()}
        elif r2.get("captures"):
            counts = {}
            for c in r2["captures"]:
                if not c.get("modulation"):
                    continue
                counts.setdefault(str(c["modulation"]), {})
                key = f"{c.get('snr_db'):g}" if c.get("snr_db") is not None else "—"
                counts[str(c["modulation"])][key] = counts[str(c["modulation"])].get(key, 0) + 1
        if counts:
            if not mods_list:
                mods_list = sorted(counts.keys())
            if not snrs_list:
                keys = set()
                for row in counts.values():
                    keys.update(row.keys())
                snrs_list = sorted(keys, key=lambda x: float(x) if _is_num(x) else 999)
            show_snrs = [s for s in snrs_list if any(s in counts.get(m, {}) for m in mods_list)] or snrs_list
            self.distribution_table.setVisible(True)
            self.distribution_table.setColumnCount(len(show_snrs) + 2)
            self.distribution_table.setHorizontalHeaderLabels(["Modulation"] + [f"SNR {s} dB" for s in show_snrs] + ["Total"])
            self.distribution_table.setRowCount(len(mods_list))
            for r, mod in enumerate(mods_list):
                row = counts.get(mod, {})
                vals = []
                for c, snr in enumerate(show_snrs):
                    v = row.get(snr)
                    if v is None:
                        v = row.get(snr + ".0", 0)
                    vals.append(int(v) if isinstance(v, (int, float)) else 0)
                    self.distribution_table.setItem(r, c + 1, _make_item(vals[-1] if vals[-1] else "0", T.TEXT if vals[-1] else T.TEXT_MUTED, align=Qt.AlignCenter))
                self.distribution_table.setItem(r, 0, _make_item(mod, T.CYAN, bold=True))
                self.distribution_table.setItem(r, len(show_snrs) + 1, _make_item(sum(vals), T.TEXT, bold=True, align=Qt.AlignCenter))
            h = self.distribution_table.horizontalHeader().height() + 8 + sum(max(26, self.distribution_table.rowHeight(r)) for r in range(self.distribution_table.rowCount()))
            self.distribution_table.setFixedHeight(min(max(h, 80), 340))
        else:
            self.distribution_table.setVisible(False)

    # ---------------------------------------------------------- model eval
    def _render_model_eval(self) -> None:
        r2 = self._display_r2
        self.model_badge.set_status(self._statuses().get("R2.2", "NOT TESTED"))
        if not r2.get("present"):
            for tile in self.acc_tiles.values():
                tile.set_value("—", "")
            self.acc10_banner.set_kind("warn")
            self.acc10_banner.set_text("No verified R2 classification artifact loaded — accuracy at SNR ≥ 10 dB is NOT TESTED.")
            self.per_mod_table.setRowCount(0)
            return
        acc = r2.get("accuracy_at_10") or {}
        models = r2.get("accuracy_at_10_models") or {}
        target = acc.get("target_pct") or r2.get("classification_target") or 90.0
        if acc.get("accuracy_pct") is not None:
            verdict = "PASS" if acc.get("pass") else "FAIL"
            self.acc_tiles["fusion10"].set_value(
                f"{acc.get('accuracy_pct'):.2f}%", f"{acc.get('correct')} / {acc.get('evaluated')} correct · target ≥ {target:.0f}%", accent=T.GREEN if acc.get("pass") else T.RED
            )
            self.acc10_banner.set_kind("ok" if acc.get("pass") else "error")
            self.acc10_banner.set_text(
                f"R2.2 accuracy at SNR ≥ 10 dB: {acc.get('correct')} / {acc.get('evaluated')} correct = {acc.get('accuracy_pct'):.2f}% "
                f"vs target ≥ {target:.0f}% → {verdict}. "
                + ("Target met." if acc.get("pass") else "Target NOT met — reported honestly as FAIL.")
                + (" Derived from per-SNR curve data." if acc.get("derived_from_curve") else "")
                + (" Derived from capture rows." if acc.get("derived_from_captures") else "")
            )
        else:
            self.acc_tiles["fusion10"].set_value("—", "not reported")
            self.acc10_banner.set_kind("warn")
            self.acc10_banner.set_text("Accuracy at SNR ≥ 10 dB is NOT TESTED — the loaded artifact does not report it.")
        for key, mkey in (("id10", "1d"), ("cnn10", "2d")):
            m = models.get(mkey) or {}
            if m.get("accuracy_pct") is not None:
                self.acc_tiles[key].set_value(f"{m.get('accuracy_pct'):.2f}%", f"{m.get('correct')} / {m.get('evaluated')} correct", accent=T.CYAN)
            else:
                self.acc_tiles[key].set_value("—", "not reported")
        overall = r2.get("overall_accuracy")
        if overall is not None:
            t1 = r2.get("top1_overall") or {}
            self.acc_tiles["overall"].set_value(fmt_pct(overall, 2), f"{t1.get('correct', '—')} / {t1.get('total', '—')} all SNR")
        else:
            self.acc_tiles["overall"].set_value("—", "not reported")
        top3 = r2.get("top3_accuracy")
        self.acc_tiles["top3"].set_value(fmt_pct(top3, 2) if top3 is not None else "—", "Top-3 accuracy")
        f1 = r2.get("macro_f1")
        self.acc_tiles["f1"].set_value(f"{f1:.3f}" if isinstance(f1, (int, float)) else "—", "macro F1")
        rows = r2.get("per_mod_accuracy") or []
        self.per_mod_table.setRowCount(len(rows))
        for r, row in enumerate(rows):
            self.per_mod_table.setItem(r, 0, _make_item(row.get("modulation"), T.CYAN, bold=True))
            self.per_mod_table.setItem(r, 1, _make_item(row.get("evaluated") if row.get("evaluated") is not None else "—", T.TEXT, align=Qt.AlignCenter))
            self.per_mod_table.setItem(r, 2, _make_item(fmt_pct(row.get("accuracy_pct")), T.TEXT, bold=True, align=Qt.AlignRight | Qt.AlignVCenter))
            self.per_mod_table.setItem(r, 3, _make_item(fmt_pct(row.get("1d_pct")) if row.get("1d_pct") is not None else "—", T.TEXT_SECONDARY, align=Qt.AlignRight | Qt.AlignVCenter))
            self.per_mod_table.setItem(r, 4, _make_item(fmt_pct(row.get("2d_pct")) if row.get("2d_pct") is not None else "—", T.TEXT_SECONDARY, align=Qt.AlignRight | Qt.AlignVCenter))
        h = self.per_mod_table.horizontalHeader().height() + 8 + sum(max(28, self.per_mod_table.rowHeight(r)) for r in range(len(rows)))
        self.per_mod_table.setFixedHeight(min(max(h, 80), 360))

    def _render_accuracy_charts(self) -> None:
        r2 = self._display_r2
        present = bool(r2.get("present"))
        curve = r2.get("accuracy_curve") or []
        acc = r2.get("accuracy_at_10") or {}
        target = acc.get("target_pct") or r2.get("classification_target") or 90.0
        max_snr = max([row.get("snr_db", 0) for row in curve], default=20.0) if curve else 20.0
        series = []
        for key, name, color in (("1d", "1D ResNet", T.CYAN), ("2d", "2D CNN", T.VIOLET), ("fusion", "Fusion", T.GREEN)):
            pts = [(row.get("snr_db"), row.get(key)) for row in curve if row.get(key) is not None]
            series.append({"name": name, "color": color, "points": pts})
        self.acc_chart.set_data(
            series=series,
            target={"value": target, "label": f"Target {target:.0f}%", "color": T.AMBER},
            shade={"xmin": 10.0, "xmax": max_snr, "label": "SNR ≥ 10 dB target region"},
            x_label="SNR (dB)", y_label="Top-1 accuracy (%)", y_min=0.0, y_max=100.0,
        )
        if curve:
            self.acc_chart.set_x_range(0.0, max_snr)
        cm = r2.get("confusion") or {}
        labels = cm.get("labels") or []
        matrix = cm.get("matrix") or []
        if labels and matrix:
            self.confusion_chart.set_data(labels, matrix, cm.get("normalized"))
        else:
            self.confusion_chart.set_data([], [])
        if not present:
            self.acc_chart_note.setText("No verified R2 classification artifact loaded — accuracy-vs-SNR chart is empty (NOT TESTED), not fabricated.")
        elif not curve:
            self.acc_chart_note.setText("Artifact is loaded but does not contain per-SNR accuracy rows — chart shows NO DATA rather than a blank or invented curve.")
        else:
            self.acc_chart_note.setText(
                "Curve values are actual blind Top-1 accuracy per SNR from classification.by_snr; shaded band marks SNR ≥ 10 dB, dashed line is the 90% target. "
                "Confusion matrix counts come from the same blind evaluation; rows = reference, columns = predicted."
            )
        self.btn_acc_png.setEnabled(self._artifact_exists("png_accuracy_vs_snr", "r2_accuracy_vs_snr.png"))
        self.btn_conf_png.setEnabled(self._artifact_exists("png_confusion_matrix", "r2_confusion_matrix.png"))

    # -------------------------------------------------------------- recovery
    def _render_recovery(self) -> None:
        r2 = self._display_r2
        self.recovery_badge.set_status(self._statuses().get("R2.3", "NOT TESTED"))
        rows = r2.get("recovery_rows") or []
        present = bool(r2.get("present"))
        target = r2.get("recovery_target") or 80.0
        overall = r2.get("recovery_overall") or {}
        if present and rows:
            n_total = sum(r.get("total") or 0 for r in rows)
            n_passed = sum(r.get("passed") or 0 for r in rows)
            overall_rate = overall.get("crc_rate")
            if overall_rate is None and n_total:
                overall_rate = n_passed / n_total * 100.0
            all_pass = all(bool(r.get("pass")) for r in rows)
            header_status = "PASS" if all_pass else "FAIL"
            self.recovery_banner.set_kind("ok" if all_pass else "error")
            self.recovery_banner.set_text(
                f"R2.3 end-to-end CRC at SNR ≥ 12 dB ({r2.get('recovery_path') or 'primary path'}): "
                f"overall {fmt_pct(overall_rate, 2)} ({n_passed}/{n_total} eligible captures) · per-modulation target ≥ {target:.0f}% → {header_status}. "
                + ("All modulations meet the target." if all_pass else "One or more modulations are below target — reported honestly as FAIL; failed and frame-not-found captures remain in the denominator.")
            )
            self.recovery_table.setRowCount(len(rows))
            for r, row in enumerate(rows):
                ok = bool(row.get("pass"))
                self.recovery_table.setItem(r, 0, _make_item(row.get("modulation"), T.CYAN, bold=True))
                for c, key in ((1, "total"), (2, "passed"), (3, "failed"), (4, "frame_not_found")):
                    self.recovery_table.setItem(r, c, _make_item(row.get(key) if row.get(key) is not None else "—", T.TEXT, align=Qt.AlignRight | Qt.AlignVCenter))
                self.recovery_table.setItem(r, 5, _make_item(fmt_pct(row.get("crc_rate")), T.GREEN if ok else T.RED, bold=True, align=Qt.AlignRight | Qt.AlignVCenter))
                self.recovery_table.setItem(r, 6, _make_item(fmt_pct(row.get("payload_rate")), T.TEXT_SECONDARY, align=Qt.AlignRight | Qt.AlignVCenter))
                self.recovery_table.setItem(r, 7, _make_item(fmt_pct(row.get("threshold", target)), T.TEXT_SECONDARY, align=Qt.AlignRight | Qt.AlignVCenter))
                self.recovery_table.setItem(r, 8, _make_item("PASS" if ok else "FAIL", T.GREEN if ok else T.RED, bold=True, align=Qt.AlignCenter))
            self.recovery_table.resizeColumnsToContents()
            for c, w in ((0, 115), (8, 80)):
                self.recovery_table.setColumnWidth(c, max(w, self.recovery_table.columnWidth(c)))
            h = self.recovery_table.horizontalHeader().height() + 8 + sum(max(28, self.recovery_table.rowHeight(r)) for r in range(len(rows)))
            self.recovery_table.setFixedHeight(min(max(h, 80), 340))

            # Per-mod CRC bars (80% line)
            bart = {"value": target, "label": f"Target {target:.0f}%", "color": T.AMBER}
            self.crc_bar.set_data(
                categories=[str(r.get("modulation")) for r in rows],
                series=[
                    {"name": "CRC pass rate", "color": T.CYAN, "values": [r.get("crc_rate") for r in rows]},
                    {"name": "Payload exact rate", "color": T.VIOLET, "values": [r.get("payload_rate") for r in rows]},
                ],
                target=bart, y_min=0.0, y_max=100.0,
            )
            curve = r2.get("crc_curve") or []
            crc_pts = [(row.get("snr_db"), row.get("crc_rate")) for row in curve if row.get("crc_rate") is not None]
            pay_pts = [(row.get("snr_db"), row.get("payload_rate")) for row in curve if row.get("payload_rate") is not None]
            self.crc_line.set_data(
                series=[
                    {"name": "CRC pass rate", "color": T.CYAN, "points": crc_pts},
                    {"name": "Payload exact rate", "color": T.VIOLET, "points": pay_pts},
                ],
                target=bart, x_label="SNR (dB)", y_label="Rate (%)", y_min=0.0, y_max=100.0,
            )
            if curve:
                max_snr = max([row.get("snr_db", 0) for row in curve], default=20.0)
                self.crc_line.set_x_range(0.0, max_snr)
            # False positives & denominator policy
            fp = r2.get("false_positives") or {}
            fp_items = [
                ("Denominator policy", str(r2.get("recovery_denominator_policy") or "—")),
                ("Ground-truth usage", str((r2.get("recovery") or {}).get("ground_truth_usage") or "post-inference evaluation only")),
                ("CRC pass but payload mismatch", str(fp.get("crc_pass_but_payload_mismatch", "—"))),
                ("OOD noise CRC passes", f"{fp.get('ood_noise_crc_passes', '—')} / {fp.get('ood_captures', '—')} OOD captures"),
                ("OOD false-positive rate", fmt_pct(fp.get("ood_false_positive_rate_pct")) if fp.get("ood_false_positive_rate_pct") is not None else "—"),
                ("Recovery path", str(r2.get("recovery_path") or "—")),
            ]
            self.recovery_fp_grid.set_items(fp_items)
            self.recovery_note.setText(
                "Per-modulation rows are at SNR ≥ 12 dB with eligible captures in the denominator (passed + failed + frame-not-found). "
                "CRC is computed from recovered bits; payload comparison is exact against the independent reference payload. "
                "Bar chart uses a 80% target line; the CRC-vs-SNR chart shows the measured recovery curve."
            )
            self.recovery_table.setVisible(True)
        else:
            self.recovery_banner.set_kind("warn")
            self.recovery_banner.set_text(
                "Recovery results are NOT TESTED — " + ("no per-modulation CRC rows in the artifact." if present else "no verified R2 artifact loaded.")
            )
            self.recovery_table.setRowCount(0)
            self.recovery_table.setVisible(False)
            self.recovery_fp_grid.set_items([("Recovery path", str(r2.get("recovery_path") or "—")), ("Denominator policy", str(r2.get("recovery_denominator_policy") or "—"))])
            self.crc_bar.set_data([], [])
            self.crc_line.set_data([])
            self.recovery_note.setText("No recovery data available — charts stay empty (NO DATA) rather than showing invented values.")
        self.btn_permod_png.setEnabled(self._artifact_exists("png_per_mod_crc", "r2_per_mod_crc_snr_ge_12.png"))
        self.btn_crc_png.setEnabled(self._artifact_exists("png_crc_vs_snr", "r2_crc_vs_snr.png"))

    # ------------------------------------------------------------------ topk
    def _render_topk(self) -> None:
        r2 = self._display_r2
        self.topk_badge.set_status(self._statuses().get("R2.4", "NOT TESTED"))
        tk = r2.get("topk") or {}
        present = bool(r2.get("present"))
        target = r2.get("recovery_target") or 80.0
        if present and tk.get("present"):
            t1 = tk.get("top1") or {}
            t2 = tk.get("topk") or {}
            imp = tk.get("improvement_pp")
            rel = tk.get("relative_pct")
            self.topk_tiles["top1"].set_value(fmt_pct(t1.get("crc_rate"), 2) if t1.get("crc_rate") is not None else "—", f"{t1.get('successes', '—')} / {t1.get('evaluated', '—')} · {fmt_pct(t1.get('payload_rate'), 1)} payload")
            self.topk_tiles["topk"].set_value(fmt_pct(t2.get("crc_rate"), 2) if t2.get("crc_rate") is not None else "—", f"{t2.get('successes', '—')} / {t2.get('evaluated', '—')} · {fmt_pct(t2.get('payload_rate'), 1)} payload", accent=T.CYAN)
            self.topk_tiles["delta"].set_value(_rt(imp), "Top-K − Top-1 (pp)", accent=T.GREEN if (imp or 0) > 0 else (T.AMBER if imp is not None else T.TEXT_MUTED))
            self.topk_tiles["rel"].set_value(f"{rel:+.1f}%" if rel is not None else "—", "relative change (baseline zero → n/a)", accent=T.GREEN if (rel or 0) > 0 else T.TEXT_SECONDARY)
            self.topk_tiles["payload"].set_value(f"{fmt_pct(t1.get('payload_rate'), 1)} → {fmt_pct(t2.get('payload_rate'), 1)}", "exact payload recovery", accent=T.CYAN)
            self.topk_tiles["k"].set_value(str(tk.get("K") if tk.get("K") is not None else "—"), "Top-K beam width")
            if imp is not None and imp > 0:
                self.topk_banner.set_kind("ok")
                verdict = f"Top-K beam improved CRC-pass rate by {imp:+.2f} pp" + (f" ({rel:+.1f}% relative)" if rel is not None else " (baseline zero: relative % undefined)") + "."
            elif imp is not None:
                self.topk_banner.set_kind("error")
                verdict = f"Top-K beam did NOT improve CRC-pass rate: {imp:+.2f} pp" + (f" ({rel:+.1f}% relative)" if rel is not None else "") + ". Reported honestly — no gain is hidden or fabricated."
            else:
                self.topk_banner.set_kind("warn")
                verdict = "Top-1 vs Top-K comparison was measured, but the improvement value is missing from the artifact."
            self.topk_banner.set_text(
                verdict + f" Top-1: {fmt_pct(t1.get('crc_rate'), 2)} CRC / {fmt_pct(t1.get('payload_rate'), 2)} payload; "
                f"Top-K (K={tk.get('K')}): {fmt_pct(t2.get('crc_rate'), 2)} CRC / {fmt_pct(t2.get('payload_rate'), 2)} payload at SNR ≥ 12 dB. "
                + ("Identical captures, checkpoints and preprocessing for both modes." if not tk.get("derived_from_captures") else "Derived from per-capture Top-1/Top-K CRC outcomes.")
            )
            # Per-mod table
            pm = tk.get("per_modulation") or []
            self.topk_table.setRowCount(len(pm))
            for r, row in enumerate(pm):
                t1c = row.get("top1_crc_rate")
                t2c = row.get("topk_crc_rate")
                d = row.get("improvement_pp")
                if d is None and t1c is not None and t2c is not None:
                    d = t2c - t1c
                self.topk_table.setItem(r, 0, _make_item(row.get("modulation"), T.CYAN, bold=True))
                self.topk_table.setItem(r, 1, _make_item(fmt_pct(t1c), T.TEXT_SECONDARY, align=Qt.AlignRight | Qt.AlignVCenter))
                self.topk_table.setItem(r, 2, _make_item(fmt_pct(t2c), T.TEXT, bold=True, align=Qt.AlignRight | Qt.AlignVCenter))
                self.topk_table.setItem(r, 3, _make_item(f"{d:+.1f} pp" if d is not None else "—", T.GREEN if (d or 0) > 0 else (T.RED if (d or 0) < 0 else T.TEXT_MUTED), bold=True, align=Qt.AlignRight | Qt.AlignVCenter))
                self.topk_table.setItem(r, 4, _make_item(fmt_pct(row.get("top1_payload_rate")) if row.get("top1_payload_rate") is not None else "—", T.TEXT_SECONDARY, align=Qt.AlignRight | Qt.AlignVCenter))
                self.topk_table.setItem(r, 5, _make_item(fmt_pct(row.get("topk_payload_rate")) if row.get("topk_payload_rate") is not None else "—", T.TEXT_SECONDARY, align=Qt.AlignRight | Qt.AlignVCenter))
            h = self.topk_table.horizontalHeader().height() + 8 + sum(max(28, self.topk_table.rowHeight(r)) for r in range(len(pm)))
            self.topk_table.setFixedHeight(min(max(h, 80), 340)) if pm else self.topk_table.setFixedHeight(0)
            self.topk_table.setVisible(bool(pm))
            # Charts
            self.topk_overall_chart.set_data(
                ["Top-1 only", f"Top-K beam (K={tk.get('K')})"],
                [
                    {"name": "CRC pass rate", "color": T.CYAN, "values": [t1.get("crc_rate"), t2.get("crc_rate")]},
                    {"name": "Payload exact rate", "color": T.VIOLET, "values": [t1.get("payload_rate"), t2.get("payload_rate")]},
                ],
                target={"value": target, "label": f"Target {target:.0f}%", "color": T.AMBER},
            )
            cats = [str(r.get("modulation")) for r in pm]
            self.topk_mod_chart.set_data(
                cats,
                [
                    {"name": "Top-1 only CRC", "color": T.TEXT_SECONDARY, "values": [r.get("top1_crc_rate") for r in pm]},
                    {"name": "Top-K beam CRC", "color": T.CYAN, "values": [r.get("topk_crc_rate") for r in pm]},
                ],
                target={"value": target, "label": f"Target {target:.0f}%", "color": T.AMBER},
            )
            raw_tk = tk.get("raw") if isinstance(tk.get("raw"), dict) else {}
            raw_comp = raw_tk.get("comparison") if isinstance(raw_tk.get("comparison"), dict) else {}
            avg_lat = raw_comp.get("avg_latency_ms") if isinstance(raw_comp.get("avg_latency_ms"), dict) else {}
            lat1 = avg_lat.get("top1_capture_avg")
            latk = avg_lat.get("topk_capture_avg")
            if lat1 is None:
                lat1 = t1.get("latency_ms")
            if latk is None:
                latk = t2.get("latency_ms")
            mode_a = raw_tk.get("mode_a") if isinstance(raw_tk.get("mode_a"), dict) else {}
            mode_b = raw_tk.get("mode_b") if isinstance(raw_tk.get("mode_b"), dict) else {}
            cands_a = mode_a.get("total_evaluated_candidates") or mode_a.get("total_candidates_evaluated")
            cands_b = mode_b.get("total_evaluated_candidates") or mode_b.get("total_candidates_evaluated")
            info = [
                ("Beam K", str(tk.get("K") if tk.get("K") is not None else "—")),
                ("Candidate policy", str(tk.get("candidate_policy") or "—")),
                ("Captures evaluated", f"Top-1: {t1.get('evaluated', '—')} · Top-K: {t2.get('evaluated', '—')}"),
                ("Candidates evaluated", f"Top-1: {cands_a if cands_a is not None else '—'} · Top-K: {cands_b if cands_b is not None else '—'}"),
                ("Avg recovery latency / capture", f"Top-1: {fmt_ms(lat1)} · Top-K: {fmt_ms(latk)}"),
                ("False-positive rate", f"Top-1: {fmt_pct(t1.get('false_positive_rate'))} · Top-K: {fmt_pct(t2.get('false_positive_rate'))}"),
                ("Comparison status", str(tk.get("status_raw") or "—")),
            ]
            self.topk_info_grid.set_items(info)
            self.topk_note.setText(
                "Top-1 only evaluates the highest-priority candidate; the Top-K beam evaluates multiple ranked candidates on the same captures and selects a winner strictly by evidence (CRC + payload). "
                "Latency figures are per-capture averages from the artifact. Negative or zero improvement is reported as measured, never hidden."
            )
        else:
            for tile in self.topk_tiles.values():
                tile.set_value("—", "")
            self.topk_banner.set_kind("warn")
            self.topk_banner.set_text(
                "Top-1 vs Top-K comparison is NOT TESTED — " + ("the loaded artifact does not contain Top-K comparison evidence." if present else "no verified R2 artifact loaded.")
            )
            self.topk_table.setRowCount(0)
            self.topk_table.setVisible(False)
            self.topk_info_grid.set_items([("Beam K", "—"), ("Candidate policy", "—"), ("Evaluated candidates", "—"), ("False-positive rate", "—")])
            self.topk_overall_chart.set_data([], [])
            self.topk_mod_chart.set_data([], [])
            self.topk_note.setText("No Top-K comparison data available — charts stay empty (NO DATA) rather than showing invented values.")
        self.btn_topk_png.setEnabled(self._artifact_exists("png_topk_overall", "r2_topk_overall.png"))
        self.btn_topk_mod_png.setEnabled(self._artifact_exists("png_topk_per_mod", "r2_topk_per_mod.png"))

    # -------------------------------------------------------------- captures
    def _render_captures(self) -> None:
        r2 = self._display_r2
        rows = r2.get("captures") or []
        self.captures_model.set_rows(rows)
        total = r2.get("captures_total")
        self.captures_count_label.setText(
            f"{len(rows)} capture row(s) shown" + (f" of {total}" if total is not None and total != len(rows) else "")
            + (f" · {r2.get('mode')} mode" if r2.get("present") else "")
            + (" · reference truth shown for post-hoc analysis only" if rows else "")
        )
        self.captures_empty_banner.setVisible(len(rows) == 0)
        self.captures_empty_banner.set_text(
            "No per-capture rows available — " + ("the artifact contains aggregate results only." if r2.get("present") else "run the benchmark or load the verified artifact.")
        )
        for c, w in ((0, 125), (1, 72), (2, 62), (3, 90), (4, 78), (5, 78), (6, 55), (7, 55), (8, 72), (9, 78), (10, 92), (11, 46), (12, 52), (13, 96), (14, 78), (15, 240)):
            self.captures_view.setColumnWidth(c, w)

    def _on_capture_row_activated(self, index: QModelIndex) -> None:
        if not index.isValid() or index.row() >= len(self.captures_model.rows):
            return
        row = self.captures_model.rows[index.row()]
        from .common import TextDetailDialog

        payload = {
            "capture": {k: v for k, v in row.items() if k not in {"candidates", "candidate_raw", "raw", "reference", "blind", "frame", "crc_info", "sync", "demod", "pipeline"}},
            "reference": row.get("reference"),
            "reference_payload": row.get("reference_payload"),
            "payload_hex": row.get("payload_hex"),
            "candidate_evidence": row.get("candidates") or [],
        }
        TextDetailDialog(
            f"Capture {row.get('capture_id')} — detailed record",
            json.dumps(payload, indent=2, ensure_ascii=False, default=str),
            parent=self,
            subtitle="Reference truth shown for post-hoc analysis only; blind inference outputs are stored separately.",
        ).exec()

    # ------------------------------------------------------------ demo cases
    def _build_demo_cases(self) -> List[Dict[str, Any]]:
        r2 = self._display_r2
        cases: List[Dict[str, Any]] = []
        ex = r2.get("examples") or {}
        rows = r2.get("captures") or []
        row_by_id = {str(r.get("capture_id")): r for r in rows}
        seen = set()
        for role, tag in (("success", "CASE S"), ("difficult", "CASE D")):
            demo = ex.get(role)
            if isinstance(demo, dict):
                cid = str(demo.get("capture_id") or f"demo-{role}")
                seen.add(cid)
                cases.append({
                    "key": f"demo:{role}:{cid}",
                    "kind": "demo",
                    "role": role,
                    "demo": demo,
                    "row": row_by_id.get(cid),
                    "capture_id": cid,
                    "label": f"{tag} · {cid} — curated {'verified-success' if role == 'success' else 'difficult / failed'} case",
                })
        for row in rows:
            cid = str(row.get("capture_id"))
            if cid in seen:
                continue
            seen.add(cid)
            cases.append({
                "key": f"row:{cid}",
                "kind": "row",
                "role": None,
                "demo": None,
                "row": row,
                "capture_id": cid,
                "label": f"ANON · {cid}",
            })
        return cases

    def _render_demo(self, reset: bool = True) -> None:
        r2 = self._display_r2
        self._demo_cases = self._build_demo_cases()
        self.case_combo.blockSignals(True)
        self.case_combo.clear()
        for case in self._demo_cases:
            self.case_combo.addItem(case["label"], case)
        self.case_combo.blockSignals(False)
        if self._demo_cases:
            # prefer curated success case, then difficult, then first row
            pick = 0
            for i, c in enumerate(self._demo_cases):
                if c["kind"] == "demo" and c["role"] == "success":
                    pick = i
                    break
            self.case_combo.setCurrentIndex(pick)
            self._demo_case = self._demo_cases[pick]
        else:
            self._demo_case = None
        self.btn_success_case.setEnabled(any(c["kind"] == "demo" and c["role"] == "success" for c in self._demo_cases))
        self.btn_difficult_case.setEnabled(any(c["kind"] == "demo" and c["role"] == "difficult" for c in self._demo_cases))
        self.case_combo.setEnabled(bool(self._demo_cases))
        if reset:
            self._reset_demo(
                "Select an anonymous capture and press RUN BLIND ANALYSIS. Reference truth stays hidden until REVEAL."
                if (r2.get("present") and self._demo_cases)
                else "No capture evidence available yet — run the benchmark or load the verified official artifact."
            )
        else:
            self._update_controls()

    def _on_case_changed(self, idx: int) -> None:
        case = self.case_combo.itemData(idx) if idx >= 0 else None
        self._demo_case = case if isinstance(case, dict) else None
        self._reset_demo(
            f"Anonymous capture {self._demo_case.get('capture_id')} selected — press RUN BLIND ANALYSIS. Reference truth stays hidden until REVEAL."
            if self._demo_case else "No capture selected."
        )
        self._update_controls()

    def _reset_demo(self, message: str) -> None:
        self._demo_blind = None
        self._demo_ref = None
        self._demo_blind_done = False
        self._demo_revealed = False
        self._demo_live_blind = False
        self._demo_live_reveal = False
        self._demo_fallback = False
        self.demo_pred_grid.set_items([
            ("Fusion prediction", "—"), ("Fusion confidence", "—"),
            ("1D ResNet", "—"), ("2D CNN", "—"),
            ("Baud estimate", "—"), ("Top-3 candidates", "—"),
            ("Candidates evaluated", "—"), ("Input mode", "—"),
        ])
        self.demo_top3_label.setText("Top-3: —")
        self.demo_cand_table.setRowCount(0)
        self.demo_cand_table.setFixedHeight(110)
        self.demo_candidates_note.setText("Run blind analysis to load the evaluated candidate beam.")
        self.demo_pipeline_grid.set_items([
            ("Sync lock", "—"), ("Sync score", "—"), ("Symbols recovered", "—"), ("Demod status", "—"),
            ("Frame / CRC", "—"), ("CRC pass", "—"), ("Recovered payload", "—"), ("Top-K winner", "—"),
        ])
        self.demo_ref_hint.setVisible(True)
        self.demo_ref_hint.setText("Run blind analysis first. The reference modulation, SNR and payload remain hidden until you press REVEAL REFERENCE RESULT.")
        self.demo_ref_badge.set_status("NOT TESTED", text="○ HIDDEN UNTIL REVEAL")
        self.demo_ref_grid.setVisible(False)
        self.demo_compare_label.setVisible(False)
        self.demo_compare_grid.setVisible(False)
        self.demo_status_banner.set_kind("info")
        self.demo_status_banner.set_text(message)
        self._update_demo_provenance()
        self._update_controls()

    def _update_demo_provenance(self) -> None:
        r2 = self._display_r2
        case = self._demo_case
        if not case or not r2.get("present"):
            self.demo_prov_note.setText("Provenance: no verified R2 artifact / capture evidence loaded.")
            return
        mode_txt = "QUICK DIAGNOSTIC (not official evidence)" if r2.get("is_quick") else "verified official artifact"
        if self._demo_live_blind:
            reveal_txt = (
                "Reference reveal was run separately via run_single_capture_demo(capture_id, reveal_reference=True)."
                if self._demo_live_reveal
                else "Reference has NOT been attached to this blind run (runner called with reveal_reference=False)."
            )
            self.demo_prov_note.setText(
                f"Provenance: LIVE blind analysis via phase2.mentor_demo.r2_benchmark.run_single_capture_demo("
                f"'{case.get('capture_id')}', reveal_reference=False) for {mode_txt}. The runner loaded ONLY the persisted blind .npy + sample rate; "
                f"ground truth is not passed into inference. {reveal_txt}"
            )
            return
        if self._demo_fallback:
            self.demo_prov_note.setText(
                f"Provenance: runner unavailable/failed — showing STORED blind evidence from {mode_txt} ({relpath(r2.get('path'))}) for {case.get('capture_id')}. "
                "Predictions and candidate evidence were recorded during the blind benchmark; reference is revealed separately."
            )
            return
        if case["kind"] == "demo":
            self.demo_prov_note.setText(
                f"Provenance: captures.demo['{case['role']}'] in {mode_txt} ({relpath(r2.get('path'))}) · "
                f"blind input {str((case.get('demo') or {}).get('blind_input_npy') or '—')} · "
                "No live runner result is available for this session; RUN BLIND ANALYSIS can execute run_single_capture_demo() live. Reference is revealed separately."
            )
        else:
            self.demo_prov_note.setText(
                f"Provenance: captures.rows in {mode_txt} ({relpath(r2.get('path'))}) · "
                "Per-capture predictions and CRC/payload outcomes recorded by the blind benchmark; candidate-level beam evidence is stored for the curated demo captures. "
                "Reference is revealed separately."
            )

    # ----------------------------------------------------------- demo logic
    def _blind_from_case(self, case: Dict[str, Any]) -> Dict[str, Any]:
        if case["kind"] == "demo":
            demo = case["demo"] or {}
            models = demo.get("models") or {}
            return {
                "models": {
                    "1d": models.get("1d") or {},
                    "2d": models.get("2d") or {},
                    "fusion": models.get("fusion") or {},
                },
                "top3": demo.get("top3") or [],
                "baud": demo.get("baud") or {},
                "candidates": demo.get("candidates") or [],
                "winner": demo.get("winner"),
                "crc_pass": demo.get("crc_pass"),
                "payload_exact": demo.get("payload_exact"),
                "mod_top1_correct": demo.get("mod_top1_correct"),
                "payload_hex": demo.get("payload_hex"),
                "candidates_evaluated": demo.get("candidates_evaluated"),
                "latency_ms": (demo.get("winner") or {}).get("latency_ms"),
                "topk_failed_reason": None,
                "kind": "demo",
                "role": case.get("role"),
            }
        row = case.get("row") or {}
        fusion = {"label": row.get("predicted_modulation"), "confidence": row.get("fusion_confidence"), "top_k": []}
        m1 = {"label": row.get("pred_1d"), "confidence": None, "top_k": []}
        m2 = {"label": row.get("pred_2d"), "confidence": None, "top_k": []}
        top3 = []
        raw_t3 = row.get("top3_fusion")
        if isinstance(raw_t3, list):
            for i, item in enumerate(raw_t3):
                if isinstance(item, dict):
                    top3.append({"rank": i + 1, "modulation": item.get("modulation") or item.get("class") or "—", "probability": item.get("probability") or item.get("prob")})
                else:
                    top3.append({"rank": i + 1, "modulation": str(item), "probability": None})
        baud_raw = row.get("baud_candidates_top")
        baud_cands = []
        if isinstance(baud_raw, list):
            for i, item in enumerate(baud_raw):
                if isinstance(item, dict):
                    baud_cands.append({"rank": i + 1, "rate_hz": item.get("rate_hz") or item.get("symbol_rate_hz") or item.get("baud"), "score": item.get("score") or item.get("probability")})
                else:
                    baud_cands.append({"rank": i + 1, "rate_hz": item, "score": None})
        winner = {
            "rank": 1,
            "modulation": row.get("topk_winner") or row.get("predicted_modulation"),
            "selected": row.get("crc_pass") is True,
            "crc_ok": row.get("crc_topk") if row.get("crc_topk") is not None else row.get("crc_top1"),
            "payload_hex": row.get("payload_hex"),
            "latency_ms": row.get("topk_latency_ms") or row.get("latency_ms"),
            "sync_ok": None, "demod_ok": None, "sync_score": None, "symbol_count": None, "demod_status": None,
            "rejection_reason": row.get("topk_failed_reason"),
        }
        return {
            "models": {"1d": m1, "2d": m2, "fusion": fusion},
            "top3": top3,
            "baud": {"best_hz": row.get("baud_est_hz"), "top_candidates": baud_cands},
            "candidates": row.get("candidates") or [],
            "winner": winner,
            "crc_pass": row.get("crc_pass"),
            "payload_exact": row.get("payload_exact"),
            "mod_top1_correct": row.get("correct"),
            "payload_hex": row.get("payload_hex"),
            "candidates_evaluated": row.get("candidates_evaluated"),
            "latency_ms": row.get("topk_latency_ms") or row.get("latency_ms"),
            "topk_failed_reason": row.get("topk_failed_reason"),
            "kind": "row",
            "role": None,
        }

    def _reference_from_case(self, case: Dict[str, Any], blind: Dict[str, Any]) -> Dict[str, Any]:
        if case["kind"] == "demo":
            demo = case["demo"] or {}
            ref = demo.get("reference") or {}
            return {
                "modulation": ref.get("modulation"),
                "snr_db": ref.get("snr_db"),
                "sps": ref.get("sps"),
                "symbol_rate_hz": ref.get("symbol_rate_hz"),
                "cfo_hz": ref.get("cfo_hz"),
                "payload_hex": ref.get("payload_hex"),
                "crc16": ref.get("crc16"),
                "predicted_modulation": demo.get("fusion_label"),
                "predicted_payload": demo.get("payload_hex"),
                "mod_top1_correct": demo.get("mod_top1_correct") if demo.get("mod_top1_correct") is not None else blind.get("mod_top1_correct"),
                "crc_pass": demo.get("crc_pass") if demo.get("crc_pass") is not None else blind.get("crc_pass"),
                "payload_exact": demo.get("payload_exact") if demo.get("payload_exact") is not None else blind.get("payload_exact"),
                "failed_reason": None,
                "candidates_evaluated": demo.get("candidates_evaluated"),
                "source": "captures.demo",
            }
        row = case.get("row") or {}
        winner = blind.get("winner") or {}
        return {
            "modulation": row.get("modulation"),
            "snr_db": row.get("snr_db"),
            "sps": None,
            "symbol_rate_hz": None,
            "cfo_hz": None,
            "payload_hex": row.get("reference_payload"),
            "crc16": None,
            "predicted_modulation": row.get("predicted_modulation"),
            "predicted_payload": row.get("payload_hex"),
            "mod_top1_correct": row.get("correct"),
            "crc_pass": row.get("crc_pass"),
            "payload_exact": row.get("payload_exact"),
            "failed_reason": row.get("topk_failed_reason"),
            "candidates_evaluated": row.get("candidates_evaluated"),
            "source": "captures.rows",
        }

    def _demo_dataset_dir(self) -> Optional[str]:
        """Dataset directory for the single-capture runner, matching the displayed artifact."""
        r2 = self._display_r2
        art = r2.get("artifacts") or {}
        ds_dir = art.get("dataset_dir") or (r2.get("dataset") or {}).get("dataset_dir")
        if ds_dir:
            rp = resolve_path(ds_dir)
            if rp is not None and rp.is_dir():
                return str(rp)
        if r2.get("is_quick"):
            cand = ARTIFACT_DIR / "quick" / "benchmark_dataset"
            if cand.is_dir():
                return str(cand)
        return None

    # -- live single-capture runner output normalization ---------------------
    @staticmethod
    def _runner_model(raw: Any) -> Dict[str, Any]:
        if not isinstance(raw, dict):
            return {"label": None, "confidence": None, "top_k": []}
        top_k = []
        for item in raw.get("top_k") or []:
            if isinstance(item, dict):
                top_k.append({
                    "modulation": item.get("class") or item.get("modulation") or item.get("label"),
                    "probability": item.get("probability", item.get("prob")),
                })
        return {
            "label": raw.get("predicted_class") or raw.get("modulation") or raw.get("label"),
            "confidence": raw.get("confidence"),
            "top_k": top_k,
        }

    def _blind_from_analysis(self, analysis: Dict[str, Any]) -> Dict[str, Any]:
        """Maps blind_analyze_capture() output (live runner) onto the demo panel model."""
        cls = analysis.get("classification") or {}
        m1 = self._runner_model(cls.get("resnet1d"))
        m2 = self._runner_model(cls.get("spectrogram_cnn"))
        mf = self._runner_model(cls.get("fusion"))
        top3 = [{"rank": i + 1, "modulation": x["modulation"], "probability": x.get("probability")} for i, x in enumerate(mf.get("top_k") or []) if x.get("modulation")]
        if not top3:
            top3 = [{"rank": i + 1, "modulation": x["modulation"], "probability": x.get("probability")} for i, x in enumerate(m1.get("top_k") or []) if x.get("modulation")]
        baud_raw = analysis.get("baud_estimation") or {}
        baud_cands = []
        for i, c in enumerate(baud_raw.get("top_candidates") or []):
            if isinstance(c, dict):
                baud_cands.append({"rank": c.get("rank") or i + 1, "rate_hz": c.get("rate_hz"), "score": c.get("score")})
        baud = {"best_hz": baud_raw.get("best_symbol_rate_hz") or baud_raw.get("best_hz"), "top_candidates": baud_cands}
        candidates = normalize_candidate_evidence(analysis.get("candidates") or [])
        winner = next((c for c in candidates if c.get("selected") or c.get("winner")), None)
        topk = analysis.get("topk") or {}
        top1 = analysis.get("top1") or {}
        gen = analysis.get("candidate_generation") or {}
        failed_reason = topk.get("reason")
        if winner is None:
            # No candidate passed CRC: represent the Top-K outcome as the "winner" summary.
            # Synchronization/demodulation evidence is aggregated from the evaluated
            # candidates so "no valid frame" is not misreported as "no sync".
            any_sync = any(bool(c.get("sync_ok")) for c in candidates)
            any_demod = any(bool(c.get("demod_ok")) for c in candidates)
            if candidates and (not failed_reason or "no candidates evaluated" in str(failed_reason).lower()):
                failed_reason = f"No CRC-verified candidate in the Top-K beam ({len(candidates)} candidates evaluated)"
            failed_reason = failed_reason or "no CRC-verified candidate in beam"
            winner = {
                "rank": None,
                "modulation": topk.get("winner_modulation") or "—",
                "selected": False,
                "crc_ok": to_bool_loose(topk.get("crc_pass")),
                "payload_hex": topk.get("payload_hex") or None,
                "latency_ms": topk.get("latency_ms"),
                "sync_ok": any_sync,
                "sync_score": None,
                "symbol_count": None,
                "demod_status": None,
                "demod_ok": any_demod,
                "rejection_reason": failed_reason,
            }
        payload_hex = topk.get("payload_hex") or (winner.get("payload_hex") if isinstance(winner, dict) else None)
        return {
            "models": {"1d": m1, "2d": m2, "fusion": mf},
            "top3": top3,
            "baud": baud,
            "candidates": candidates,
            "winner": winner,
            "crc_pass": to_bool_loose(topk.get("crc_pass")),
            "payload_exact": None,
            "mod_top1_correct": None,
            "payload_hex": payload_hex,
            "candidates_evaluated": topk.get("candidates_evaluated") or gen.get("candidates_evaluated") or len(candidates),
            "latency_ms": topk.get("latency_ms") or (winner.get("latency_ms") if isinstance(winner, dict) else None),
            "topk_failed_reason": failed_reason if not to_bool_loose(topk.get("crc_pass")) else None,
            "top1": top1,
            "timings": analysis.get("timings") or {},
            "kind": "live",
            "role": None,
        }

    def _start_demo_worker(self, reveal: bool) -> None:
        case = self._demo_case
        if case is None:
            return
        self._demo_worker = SingleCaptureWorker(
            capture_id=str(case.get("capture_id")),
            reveal_reference=reveal,
            dataset_dir=self._demo_dataset_dir(),
            parent=self,
        )
        self._demo_worker.progress.connect(self._on_demo_progress)
        if reveal:
            self._demo_worker.finished_ok.connect(self._on_demo_reveal_finished)
        else:
            self._demo_worker.finished_ok.connect(self._on_demo_blind_finished)
        self._demo_worker.failed.connect(self._on_demo_worker_failed)
        self._update_controls()
        self._demo_worker.start()

    def _on_demo_progress(self, message: str) -> None:
        self.demo_status_banner.set_kind("info")
        self.demo_status_banner.set_text(str(message))
        self.prog_phase.setText("single-capture demo")
        self.prog_message.setText(str(message))

    def _run_blind_analysis(self) -> None:
        case = self._demo_case
        if not case:
            self.demo_status_banner.set_kind("warn")
            self.demo_status_banner.set_text("No anonymous capture selected. Load the official artifact or run the benchmark first.")
            return
        if not self._display_r2.get("present"):
            self.demo_status_banner.set_kind("warn")
            self.demo_status_banner.set_text("No verified R2 artifact loaded — blind analysis evidence is unavailable (NOT TESTED).")
            return
        if self._demo_worker is not None and self._demo_worker.isRunning():
            return
        # Reset only the demo panels (keep case selection); do not wipe the artifact tables
        self._demo_blind = None
        self._demo_ref = None
        self._demo_blind_done = False
        self._demo_revealed = False
        self._demo_live_blind = False
        self._demo_live_reveal = False
        self._demo_fallback = False
        self._render_demo_panels_empty()
        self.demo_ref_hint.setText("Blind analysis is running. The reference remains hidden and will only be revealed on a separate REVEAL step.")
        self.demo_ref_badge.set_status("NOT TESTED", text="○ REFERENCE HIDDEN")
        self.demo_ref_grid.setVisible(False)
        self.demo_compare_label.setVisible(False)
        self.demo_compare_grid.setVisible(False)
        self.demo_status_banner.set_kind("info")
        self.demo_status_banner.set_text(
            f"Running REAL blind analysis for {case.get('capture_id')} via run_single_capture_demo(capture_id, reveal_reference=False) in a worker thread — "
            "the runner loads only the persisted blind .npy + sample rate (models load ~5 s). Reference is not attached."
        )
        self._update_demo_provenance()
        self._update_controls()
        self._start_demo_worker(reveal=False)

    def _on_demo_blind_finished(self, payload: Dict[str, Any]) -> None:
        self._demo_worker = None
        case = self._demo_case
        if case is None:
            return
        result = payload.get("result") or {}
        analysis = result.get("blind_analysis") or {}
        if not analysis:
            self._apply_artifact_fallback("Live runner returned no blind_analysis payload")
            return
        self._demo_blind = self._blind_from_analysis(analysis)
        self._demo_ref = None
        self._demo_blind_done = True
        self._demo_revealed = False
        self._demo_live_blind = True
        self._demo_live_reveal = False
        self._demo_fallback = False
        self._render_blind_panels(case, self._demo_blind)
        self.demo_ref_hint.setVisible(True)
        self.demo_ref_hint.setText(
            "Blind analysis complete (live runner, reference NOT attached). Press REVEAL REFERENCE RESULT to run the post-hoc reveal and compare predicted vs reference and payload."
        )
        self.demo_ref_badge.set_status("NOT TESTED", text="○ REFERENCE HIDDEN")
        self.demo_ref_grid.setVisible(False)
        self.demo_compare_label.setVisible(False)
        self.demo_compare_grid.setVisible(False)
        mode_txt = "quick diagnostic (not official)" if self._display_r2.get("is_quick") else "official benchmark dataset"
        self.demo_status_banner.set_kind("ok")
        self.demo_status_banner.set_text(
            f"LIVE blind analysis complete for {case.get('capture_id')} ({mode_txt}) — predictions, candidate evidence, sync/demod and frame/CRC shown. "
            "Reference is held out (runner called with reveal_reference=False). Press REVEAL REFERENCE RESULT for the separate reveal + comparison."
        )
        self._update_demo_provenance()
        self._update_controls()

    def _apply_artifact_fallback(self, reason: str) -> None:
        """Falls back to stored artifact evidence when the live runner is unavailable/fails."""
        case = self._demo_case
        if case is None:
            self._update_controls()
            return
        self._demo_worker = None
        try:
            blind = self._blind_from_case(case)
            ref = self._reference_from_case(case, blind)
        except Exception as exc:
            self._demo_blind_done = False
            self.demo_status_banner.set_kind("error")
            self.demo_status_banner.set_text(f"Blind analysis failed and no stored artifact evidence is usable: {reason} ({exc})")
            self._update_controls()
            return
        self._demo_blind = blind
        self._demo_ref = ref
        self._demo_blind_done = True
        self._demo_revealed = False
        self._demo_live_blind = False
        self._demo_live_reveal = False
        self._demo_fallback = True
        self._render_blind_panels(case, self._demo_blind)
        self.demo_ref_hint.setVisible(True)
        self.demo_ref_hint.setText("Blind evidence loaded from the verified artifact. Reference remains hidden until REVEAL REFERENCE RESULT.")
        self.demo_ref_badge.set_status("NOT TESTED", text="○ REFERENCE HIDDEN")
        self.demo_ref_grid.setVisible(False)
        self.demo_compare_label.setVisible(False)
        self.demo_compare_grid.setVisible(False)
        self.demo_status_banner.set_kind("warn")
        self.demo_status_banner.set_text(
            "Live runner unavailable/failed (" + reason.split("\n\n")[0] + "). "
            "Showing STORED blind evidence from the verified artifact for this capture instead; reference is still hidden until REVEAL."
        )
        self._update_demo_provenance()
        self._update_controls()

    def _on_demo_worker_failed(self, message: str) -> None:
        self._demo_worker = None
        short = str(message).split("\n\n")[0]
        if self._demo_blind_done and not self._demo_revealed:
            # Reveal failed: fall back to stored artifact reference/comparison if available
            case = self._demo_case
            if case is not None:
                try:
                    ref = self._reference_from_case(case, self._demo_blind or {})
                    self._demo_ref = ref
                    self._demo_fallback = True
                    self._show_reference(ref, note=f"Live reveal failed ({short}); reference/comparison loaded from the verified artifact for this capture.")
                    return
                except Exception:
                    pass
        self._apply_artifact_fallback(short)

    def _render_demo_panels_empty(self) -> None:
        self.demo_pred_grid.set_items([
            ("Fusion prediction", "—"), ("Fusion confidence", "—"),
            ("1D ResNet", "—"), ("2D CNN", "—"),
            ("Baud estimate", "—"), ("Top-3 candidates", "—"),
            ("Candidates evaluated", "—"), ("Input mode", "—"),
        ])
        self.demo_top3_label.setText("Top-3: —")
        self.demo_cand_table.setRowCount(0)
        self.demo_cand_table.setFixedHeight(110)
        self.demo_candidates_note.setText("Blind analysis running… candidate evidence will appear when the real runner finishes.")
        self.demo_pipeline_grid.set_items([
            ("Sync lock", "—"), ("Sync score", "—"), ("Symbols recovered", "—"), ("Demod status", "—"),
            ("Frame / CRC", "—"), ("CRC pass", "—"), ("Recovered payload", "—"), ("Top-K winner", "—"),
        ])

    def _show_reference(self, ref: Dict[str, Any], note: str = "") -> None:
        """Renders the reference + predicted-vs-reference comparison after a reveal."""
        self._demo_ref = ref
        self._demo_revealed = True
        case = self._demo_case or {}
        blind = self._demo_blind or {}
        ref_mod = ref.get("modulation") or "—"
        pred_mod = ref.get("predicted_modulation") or (blind.get("models", {}).get("fusion") or {}).get("label") or "—"
        ref_payload = ref.get("payload_hex")
        pred_payload = ref.get("predicted_payload") or blind.get("payload_hex")
        mod_ok = ref.get("mod_top1_correct")
        crc_ok = ref.get("crc_pass")
        pay_ok = ref.get("payload_exact")
        # Post-hoc payload comparison for candidate evidence (reference now available)
        if ref_payload:
            for c in (blind.get("candidates") or []):
                if c.get("payload_ok") is None and c.get("payload_hex"):
                    c["payload_ok"] = str(c.get("payload_hex")).lower() == str(ref_payload).lower()
            w = blind.get("winner")
            if isinstance(w, dict) and w.get("payload_ok") is None and w.get("payload_hex"):
                w["payload_ok"] = str(w.get("payload_hex")).lower() == str(ref_payload).lower()
            if self._demo_case is not None:
                self._render_blind_panels(self._demo_case, blind)
        self.demo_ref_grid.set_items([
            ("Reference modulation", str(ref_mod)),
            ("Reference SNR", f"{ref.get('snr_db'):.1f} dB" if isinstance(ref.get("snr_db"), (int, float)) else "—"),
            ("Symbol rate / SPS", (fmt_baud(ref.get("symbol_rate_hz")) if ref.get("symbol_rate_hz") is not None else "—") + (f" · {ref.get('sps')} sps" if ref.get("sps") is not None else "")),
            ("Reference CFO", f"{ref.get('cfo_hz'):+.1f} Hz" if ref.get("cfo_hz") is not None else "—"),
            ("Reference payload", str(ref_payload) if ref_payload not in (None, "") else "—"),
            ("Reference CRC-16", str(ref.get("crc16")) if ref.get("crc16") not in (None, "") else "—"),
            ("Reference source", str(ref.get("source") or "—")),
            ("Reveal rule", "reference revealed only after blind analysis"),
        ])
        mod_txt, mod_col = _bool_text(mod_ok, "CORRECT", "WRONG")
        crc_txt, crc_col = _bool_text(crc_ok, "PASS", "FAIL")
        pay_txt, pay_col = _bool_text(pay_ok, "EXACT MATCH", "MISMATCH")
        top1_crc = ref.get("top1_crc_pass")
        top1_pay = ref.get("top1_payload_exact")
        rescued = ref.get("rescued_by_beam")
        self.demo_compare_grid.set_items([
            ("Predicted modulation (blind) → Reference", f"{pred_mod}  →  {ref_mod}   [{mod_txt}]"),
            ("Predicted / recovered payload → Reference payload", f"{pred_payload if pred_payload not in (None, '') else '—'}  →  {ref_payload if ref_payload not in (None, '') else '—'}"),
            ("Blind Top-K CRC pass → reference check", f"{crc_txt}" + (f" · failed reason: {ref.get('failed_reason')}" if ref.get("failed_reason") and not crc_ok else "")),
            ("Exact payload recovery (Top-K beam)", f"{pay_txt}"),
            ("Top-1 baseline outcome", f"CRC {_bool_text(top1_crc)[0]} · payload {_bool_text(top1_pay)[0]}"),
            ("Rescued by Top-K beam", ("YES — Top-K recovered the payload the Top-1 candidate missed" if rescued else ("NO" if rescued is False else "—"))),
            ("Candidates evaluated", str(ref.get("candidates_evaluated")) if ref.get("candidates_evaluated") is not None else "—"),
        ])
        self.demo_ref_grid.setVisible(True)
        self.demo_compare_label.setVisible(True)
        self.demo_compare_grid.setVisible(True)
        self.demo_ref_hint.setVisible(True)
        self.demo_ref_hint.setText("Reference revealed after blind analysis. The comparison below is the verified outcome for this capture.")
        if crc_ok and pay_ok and mod_ok is not False:
            outcome = "VERIFIED SUCCESS"
            status_key, color = "PASS", T.GREEN
            self.demo_status_banner.set_kind("ok")
        elif crc_ok or mod_ok or pay_ok:
            outcome = "PARTIAL — CRC/payload/classification mixed"
            status_key, color = "PARTIAL", T.AMBER
            self.demo_status_banner.set_kind("warn")
        else:
            outcome = "DIFFICULT / FAILED"
            status_key, color = "FAIL", T.RED
            self.demo_status_banner.set_kind("error")
        self.demo_ref_badge.set_status(status_key, text=f"{T.status_glyph(status_key)} {outcome}")
        self.demo_ref_card.setStyleSheet(f"QFrame#MentorCard {{ border: 1px solid {color}; }}")
        self.demo_status_banner.set_text(
            note
            + f" Reference revealed for {case.get('capture_id')}: {outcome}. "
            f"Predicted {pred_mod} vs reference {ref_mod} ({mod_txt}); CRC {crc_txt}; payload {pay_txt}. "
            "This is the actual recorded blind outcome — no result is altered on reveal."
        )
        self._update_demo_provenance()
        self._update_controls()

    def _start_demo_reveal(self) -> None:
        case = self._demo_case
        if case is None or not self._demo_blind_done:
            self.demo_status_banner.set_kind("warn")
            self.demo_status_banner.set_text("Run blind analysis first — the reference is only revealed after a blind result exists.")
            return
        if self._demo_worker is not None and self._demo_worker.isRunning():
            return
        self.demo_status_banner.set_kind("info")
        self.demo_status_banner.set_text(
            f"Revealing reference for {case.get('capture_id')} via run_single_capture_demo(capture_id, reveal_reference=True) in a worker thread — "
            "the reference is attached only after the blind analysis completes inside the runner."
        )
        self.demo_ref_hint.setVisible(True)
        self.demo_ref_hint.setText("Reveal running in worker thread…")
        self._start_demo_worker(reveal=True)

    def _on_demo_reveal_finished(self, payload: Dict[str, Any]) -> None:
        self._demo_worker = None
        case = self._demo_case
        if case is None:
            return
        result = payload.get("result") or {}
        ref_raw = result.get("reference")
        comp = result.get("comparison") or {}
        if not isinstance(ref_raw, dict):
            # No reference available (e.g. OOD/noise capture) — fall back to stored artifact reference if present
            fallback = self._reference_from_case(case, self._demo_blind or {})
            if fallback.get("modulation") is not None:
                self._demo_fallback = True
                self._show_reference(fallback, note="Live reveal returned no reference; reference/comparison loaded from the verified artifact.")
            else:
                self.demo_status_banner.set_kind("warn")
                self.demo_status_banner.set_text("Live reveal returned no reference for this capture (e.g. OOD/noise); no verified comparison is claimed.")
                self.demo_ref_hint.setText("Reference is not available for this capture; no comparison is claimed.")
                self._update_controls()
            return
        blind = self._demo_blind or {}
        self._demo_live_reveal = True
        ref = {
            "modulation": ref_raw.get("modulation"),
            "snr_db": ref_raw.get("snr_db"),
            "sps": ref_raw.get("sps"),
            "symbol_rate_hz": ref_raw.get("symbol_rate_hz"),
            "cfo_hz": ref_raw.get("cfo_hz") if ref_raw.get("cfo_hz") is not None else (ref_raw.get("generation") or {}).get("cfo_hz"),
            "payload_hex": ref_raw.get("payload_hex"),
            "crc16": ref_raw.get("crc16"),
            "predicted_modulation": ref_raw.get("predicted_modulation") or (blind.get("models", {}).get("fusion") or {}).get("label"),
            "predicted_payload": blind.get("payload_hex"),
            "mod_top1_correct": to_bool_loose(comp.get("mod_top1_correct")),
            "crc_pass": to_bool_loose(comp.get("topk_crc_pass") if comp.get("topk_crc_pass") is not None else comp.get("crc_pass")),
            "payload_exact": to_bool_loose(comp.get("topk_payload_exact") if comp.get("topk_payload_exact") is not None else comp.get("payload_exact")),
            "top1_crc_pass": to_bool_loose(comp.get("top1_crc_pass")),
            "top1_payload_exact": to_bool_loose(comp.get("top1_payload_exact")),
            "rescued_by_beam": (
                to_bool_loose(comp.get("rescued_by_beam"))
                if comp.get("rescued_by_beam") is not None
                else (to_bool_loose(comp.get("topk_crc_pass")) is True and to_bool_loose(comp.get("top1_crc_pass")) is False)
            ),
            "failed_reason": blind.get("topk_failed_reason"),
            "candidates_evaluated": comp.get("topk_candidates_evaluated"),
            "source": "run_single_capture_demo(reveal_reference=True)",
        }
        self._show_reference(
            ref,
            note="LIVE reveal complete (run_single_capture_demo with reveal_reference=True; reference attached post-hoc).",
        )

    def _reveal_reference(self) -> None:
        if not self._demo_blind_done or self._demo_case is None:
            self.demo_status_banner.set_kind("warn")
            self.demo_status_banner.set_text("Run blind analysis first — the reference is only revealed after a blind result exists.")
            return
        if self._demo_live_blind and not self._demo_fallback:
            # Real separate reveal run through the R2 runner
            self._start_demo_reveal()
            return
        # Fallback: reveal from stored artifact evidence (runner unavailable)
        ref = self._demo_ref or self._reference_from_case(self._demo_case, self._demo_blind or {})
        if ref.get("modulation") is None and ref.get("predicted_modulation") is None:
            self.demo_status_banner.set_kind("warn")
            self.demo_status_banner.set_text("No reference result is available for this capture; no comparison is claimed.")
            return
        self._show_reference(ref, note="Reference/comparison loaded from the verified artifact (stored evidence).")

    def _render_blind_panels(self, case: Dict[str, Any], blind: Dict[str, Any]) -> None:
        models = blind.get("models") or {}
        m1, m2, mf = models.get("1d") or {}, models.get("2d") or {}, models.get("fusion") or {}
        top3 = blind.get("top3") or []
        baud = blind.get("baud") or {}
        cands = blind.get("candidates") or []
        winner = blind.get("winner") or {}
        top3_txt = " · ".join(
            f"{i + 1}. {x.get('modulation')}" + (f" ({fmt_conf(x.get('probability'))})" if x.get("probability") is not None else "")
            for i, x in enumerate(top3)
        ) if top3 else "—"
        top_baud = baud.get("top_candidates") or []
        baud_txt = " · ".join(
            f"{fmt_baud(c.get('rate_hz'))}" + (f" ({fmt_conf(c.get('score'))})" if c.get("score") is not None else "")
            for c in top_baud[:4]
        ) if top_baud else "—"
        self.demo_pred_grid.set_items([
            ("Fusion prediction", str(mf.get("label") or "—")),
            ("Fusion confidence", fmt_conf(mf.get("confidence"))),
            ("1D ResNet", str(m1.get("label") or "—") + (f" ({fmt_conf(m1.get('confidence'))})" if m1.get("confidence") is not None else "")),
            ("2D CNN", str(m2.get("label") or "—") + (f" ({fmt_conf(m2.get('confidence'))})" if m2.get("confidence") is not None else "")),
            ("Baud estimate", fmt_baud(baud.get("best_hz")) if baud.get("best_hz") is not None else "—"),
            ("Baud candidates", baud_txt),
            ("Candidates evaluated", str(blind.get("candidates_evaluated")) if blind.get("candidates_evaluated") is not None else (str(len(cands)) if cands else "—")),
            ("Input mode", "anonymous capture — reference not used" if case["kind"] == "demo" else "anonymous capture row — reference not used"),
        ])
        self.demo_top3_label.setText("Top-3: " + top3_txt)

        # Candidate evidence table
        self.demo_cand_table.setRowCount(len(cands))
        for r, c in enumerate(cands):
            self.demo_cand_table.setItem(r, 0, _make_item(c.get("rank") or r + 1, T.CYAN, bold=True, align=Qt.AlignCenter))
            self.demo_cand_table.setItem(r, 1, _make_item(c.get("modulation"), T.TEXT, bold=True))
            self.demo_cand_table.setItem(r, 2, _make_item(fmt_baud(c.get("symbol_rate_hz")) if c.get("symbol_rate_hz") is not None else "—", T.TEXT, align=Qt.AlignRight | Qt.AlignVCenter))
            for col, key in ((3, "sync_ok"), (4, "demod_ok"), (5, "crc_ok"), (6, "payload_ok")):
                txt, color = _bool_text(c.get(key))
                self.demo_cand_table.setItem(r, col, _make_item(txt, color, bold=True, align=Qt.AlignCenter))
            sel_txt, sel_color = ("WINNER", T.GREEN) if c.get("selected") else ("evaluated", T.TEXT_MUTED)
            self.demo_cand_table.setItem(r, 7, _make_item(sel_txt, sel_color, bold=bool(c.get("selected")), align=Qt.AlignCenter))
            self.demo_cand_table.setItem(r, 8, _make_item(c.get("rejection_reason") or "—", T.TEXT_SECONDARY))
        self.demo_cand_table.resizeColumnsToContents()
        for col, w in ((0, 44), (1, 90), (2, 100), (3, 58), (4, 64), (5, 52), (6, 66), (7, 80), (8, 330)):
            self.demo_cand_table.setColumnWidth(col, max(w, self.demo_cand_table.columnWidth(col)))
        h = self.demo_cand_table.horizontalHeader().height() + 8 + sum(max(28, min(46, self.demo_cand_table.rowHeight(r))) for r in range(len(cands)))
        self.demo_cand_table.setFixedHeight(min(max(h, 110), 340))
        if cands:
            n_sel = sum(1 for c in cands if c.get("selected"))
            self.demo_candidates_note.setText(
                f"{len(cands)} candidate(s) evaluated by the Top-K beam; {n_sel} selected as winner. Sync/Demod/CRC/Payload columns show actual per-candidate outcomes; rejection reasons are recorded by the pipeline. "
                + ("Reference is not used in this panel." if not self._demo_revealed else "Reference reveal is shown separately in the reference panel.")
            )
        elif case["kind"] == "row":
            self.demo_candidates_note.setText(
                "No per-candidate evidence is stored for this capture in captures.rows. Beam summary: "
                f"top-1 candidate {blind.get('winner', {}).get('modulation') or '—'} · Top-K winner {winner.get('modulation') or '—'} · "
                f"candidates evaluated {blind.get('candidates_evaluated') if blind.get('candidates_evaluated') is not None else '—'}"
                + (f" · reason: {blind.get('topk_failed_reason')}" if blind.get("topk_failed_reason") else "")
                + ". Candidate-level evidence is available for the curated CASE S / CASE D captures."
            )
        else:
            self.demo_candidates_note.setText("No candidate evidence was recorded for this capture.")

        # Sync / demod / frame / CRC panel
        crc_txt, crc_col = _bool_text(blind.get("crc_pass"), "PASS (CRC verified)", "FAIL / no valid frame")
        exact = blind.get("payload_exact")
        if exact is None and self._demo_revealed and isinstance(self._demo_ref, dict):
            # Post-hoc display after the reference reveal; the prediction itself was blind.
            exact = self._demo_ref.get("payload_exact")
        if exact is None:
            pay_txt, pay_col = "pending reference reveal", T.TEXT_MUTED
        else:
            pay_txt, pay_col = _bool_text(exact, "EXACT MATCH", "MISMATCH / not recovered")
        sync_txt, sync_col = _bool_text(winner.get("sync_ok"), "LOCKED", "NO SYNC")
        demod_txt, demod_col = _bool_text(winner.get("demod_ok"), "OK", "FAILED")
        winner_mod = winner.get("modulation") or "—"
        payload_hex = blind.get("payload_hex") or (winner.get("payload_hex") if isinstance(winner, dict) else None)
        self.demo_pipeline_grid.set_items([
            ("Top-K winner", str(winner_mod)),
            ("Sync lock", f"{sync_txt}" + (f" · score {fmt_num(winner.get('sync_score'))}" if winner.get("sync_score") is not None else "")),
            ("Symbols recovered", str(winner.get("symbol_count")) if winner.get("symbol_count") is not None else "—"),
            ("Demod status", f"{demod_txt}" + (f" · {winner.get('demod_status')}" if winner.get("demod_status") not in (None, "", "—") else "")),
            ("Frame / CRC", f"{crc_txt} · {pay_txt}"),
            ("Recovered payload", str(payload_hex) if payload_hex not in (None, "") else "—"),
            ("Candidates evaluated", str(blind.get("candidates_evaluated")) if blind.get("candidates_evaluated") is not None else (str(len(cands)) if cands else "—")),
            ("Evaluation latency", fmt_ms(blind.get("latency_ms")) if blind.get("latency_ms") is not None else "—"),
        ])
        # Color hints on the pipeline note (QGrid key values are plain labels; values carry text)
        self.demo_pipeline_card.title_label.setToolTip("") if self.demo_pipeline_card.title_label else None

    def _load_demo_case(self, role: str) -> None:
        for i, case in enumerate(self._demo_cases):
            if case["kind"] == "demo" and case["role"] == role:
                self.case_combo.blockSignals(True)
                self.case_combo.setCurrentIndex(i)
                self.case_combo.blockSignals(False)
                self._demo_case = case
                self._demo_blind = None
                self._demo_ref = None
                self._demo_blind_done = False
                self._demo_revealed = False
                self._run_blind_analysis()
                return
        # fallback to a capture row with a matching outcome if curated demo evidence is absent
        target = None
        for i, case in enumerate(self._demo_cases):
            row = case.get("row") or {}
            if role == "success" and row.get("crc_pass") is True and row.get("payload_exact") is True:
                target = (i, case)
                break
            if role == "difficult" and row.get("crc_pass") is False:
                target = (i, case)
                break
        if target is None:
            self.demo_status_banner.set_kind("warn")
            self.demo_status_banner.set_text(f"No curated {role} capture is available in the loaded artifact yet.")
            return
        i, case = target
        self.case_combo.blockSignals(True)
        self.case_combo.setCurrentIndex(i)
        self.case_combo.blockSignals(False)
        self._demo_case = case
        self._demo_blind = None
        self._demo_ref = None
        self._demo_blind_done = False
        self._demo_revealed = False
        self._run_blind_analysis()

    def shutdown(self) -> None:
        """Cancels any in-flight benchmark/demo so QThreads exit before window teardown."""
        worker = self._worker
        if worker is not None and worker.isRunning():
            try:
                worker.cancel()
                if not worker.wait(10000):
                    worker.terminate()
                    worker.wait(1500)
            except Exception:
                pass
        self._worker = None
        dw = self._demo_worker
        if dw is not None and dw.isRunning():
            try:
                if not dw.wait(20000):
                    dw.terminate()
                    dw.wait(1500)
            except Exception:
                pass
        self._demo_worker = None

    # ================================================================ workers
    def _start_run(self, mode: str) -> None:
        if (self._worker is not None and self._worker.isRunning()) or (self._demo_worker is not None and self._demo_worker.isRunning()):
            return
        self._run_mode = mode
        self._run_started_at = time.time()
        self._prog_started_at = time.time()
        self._worker = R2BenchmarkWorker(mode=mode, parent=self)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished_ok.connect(self._on_finished)
        self._worker.failed.connect(self._on_failed)
        self._worker.cancelled.connect(self._on_cancelled)
        self._set_prog_state("RUNNING")
        self.progress_bar.setRange(0, 0)
        self.progress_bar.setFormat("RUNNING" if mode == "official" else "QUICK RUN")
        self.prog_completed.setText("completed: 0 / —")
        self.prog_current.setText("current: —")
        self.prog_elapsed.setText("elapsed: 0.0 s")
        self.prog_eta.setText("eta: —")
        self.prog_failed.setText("failed: 0")
        self.prog_phase.setText("starting background worker…")
        self.prog_message.setText(
            "Running OFFICIAL benchmark in a background QThread — full dataset, 4–8 min on CUDA. The UI remains responsive; progress streams from the runner."
            if mode == "official"
            else "Running QUICK diagnostic in a background QThread — small subset (~20–40 s), NOT official evidence."
        )
        self._update_controls()
        self._worker.start()

    def _on_stop_run(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._set_prog_state("STOPPING")
            self.prog_message.setText("Stop requested — cooperative cancellation event set; waiting for the worker to finish the current step…")
            self._update_controls()

    def _set_prog_state(self, state: str) -> None:
        self.prog_state.setText(state)
        self.prog_state.setStyleSheet(self._state_style(state))

    def _on_progress(self, ev: Dict[str, Any]) -> None:
        if not isinstance(ev, dict):
            return
        etype = str(ev.get("event") or "progress")
        now = time.time()
        elapsed = ev.get("elapsed_s")
        if elapsed is None:
            elapsed = now - self._prog_started_at
        eta = ev.get("eta_s")
        completed = ev.get("completed")
        total = ev.get("total")
        failed = ev.get("failed")
        state = str(ev.get("state") or "RUNNING").upper()
        phase = str(ev.get("phase") or "")
        msg = str(ev.get("message") or "")
        self._set_prog_state("STOPPING" if self._worker is not None and self._worker.cancel_event.is_set() else state)
        if etype in {"start"}:
            self.progress_bar.setRange(0, 0)
            self.progress_bar.setFormat("RUNNING" if self._run_mode == "official" else "QUICK RUN")
            self.prog_phase.setText("starting")
        elif etype in {"phase", "start"} and phase:
            phase_lbl = {
                "dataset": "dataset generation", "classification": "blind classification",
                "recovery": "end-to-end recovery", "topk": "Top-1 vs Top-K comparison",
                "artifacts": "writing artifacts",
            }.get(phase.lower(), phase)
            self.prog_phase.setText(f"phase: {phase_lbl}")
        else:
            if phase:
                phase_lbl = {
                    "dataset": "dataset generation", "classification": "blind classification",
                    "recovery": "end-to-end recovery", "topk": "Top-1 vs Top-K comparison",
                    "artifacts": "writing artifacts",
                }.get(phase.lower(), phase)
                self.prog_phase.setText(f"phase: {phase_lbl}")
        if completed is not None or total is not None:
            self.prog_completed.setText(f"completed: {completed if completed is not None else '—'} / {total if total is not None else '—'}")
            if isinstance(completed, (int, float)) and isinstance(total, (int, float)) and total > 0:
                pct = max(0, min(100, int(completed / total * 100)))
                self.progress_bar.setRange(0, 100)
                self.progress_bar.setValue(pct)
                self.progress_bar.setFormat(f"{pct}%  ({completed}/{total})")
            elif total == 0 or completed == 0:
                self.progress_bar.setRange(0, 0)
        cur_parts = []
        if ev.get("current_modulation"):
            cur_parts.append(str(ev.get("current_modulation")))
        if ev.get("current_snr_db") is not None:
            try:
                cur_parts.append(f"SNR {float(ev.get('current_snr_db')):g} dB")
            except (TypeError, ValueError):
                cur_parts.append(f"SNR {ev.get('current_snr_db')} dB")
        if cur_parts:
            self.prog_current.setText("current: " + " @ ".join(cur_parts))
        self.prog_elapsed.setText(f"elapsed: {fmt_elapsed(elapsed)}")
        self.prog_eta.setText(f"eta: {fmt_elapsed(eta) if eta is not None else '—'}")
        if failed is not None:
            self.prog_failed.setText(f"failed: {failed}")
        if msg:
            self.prog_message.setText(msg)
        if etype == "done":
            self._set_prog_state("DONE")
            self.prog_message.setText(msg or "Runner reported DONE; writing artifacts and reloading…")
        elif etype == "error":
            self._set_prog_state("FAILED")
            self.prog_message.setText(msg or "Runner reported ERROR.")
        self._update_controls()

    def _on_finished(self, payload: Dict[str, Any]) -> None:
        self._worker = None
        mode = str(payload.get("mode") or self._run_mode or "quick")
        elapsed = payload.get("elapsed_s")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(100)
        self.progress_bar.setFormat("DONE")
        self._set_prog_state("DONE")
        self.prog_message.setText(
            f"{mode.upper()} run completed" + (f" in {fmt_elapsed(elapsed)}" if elapsed is not None else "") + ". Reloading artifact and evidence…"
        )
        self._display_mode = "official" if mode == "official" else "quick"
        self.reload_from_disk(display=self._display_mode)
        r2 = self._display_r2
        if mode == "quick":
            self._set_prog_state("DONE")
            self.prog_phase.setText("quick diagnostic complete (not official)")
            self.prog_message.setText(
                "QUICK DIAGNOSTIC complete and displayed — clearly marked NOT OFFICIAL. The official artifact was not overwritten. "
                "Use LOAD VERIFIED RESULTS or RUN BENCHMARK for official evidence."
            )
            self.data_changed.emit()  # refresh official evidence elsewhere without losing quick display? set_data keeps quick if present
        else:
            self.prog_phase.setText("official benchmark complete")
            self.prog_message.setText(
                "OFFICIAL benchmark complete. Artifact reloaded"
                + (f" ({relpath(r2.get('path'))})" if r2.get("present") else "")
                + ". Refresh requirements.json via the lead pipeline if statuses are generated separately."
            )
            self.data_changed.emit()
        self._update_controls()

    def _on_failed(self, message: str) -> None:
        self._worker = None
        self._set_prog_state("FAILED")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("FAILED")
        short = str(message).split("\n\n")[0]
        self.prog_phase.setText("run failed")
        self.prog_message.setText("Run FAILED: " + short + " — the previously displayed artifact remains; no results were fabricated.")
        self.prog_message.setToolTip(str(message))
        self._update_controls()

    def _on_cancelled(self) -> None:
        self._worker = None
        self._set_prog_state("CANCELLED")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setFormat("STOPPED")
        self.prog_phase.setText("cancelled")
        self.prog_message.setText("Run cancelled cooperatively. The previously displayed artifact remains; partial artifacts are not treated as official evidence.")
        self._update_controls()

    # ================================================================ actions
    def _update_controls(self) -> None:
        running = self._worker is not None and self._worker.isRunning()
        demo_running = self._demo_worker is not None and self._demo_worker.isRunning()
        busy = running or demo_running
        r2 = self._display_r2
        present = bool(r2.get("present"))
        self.btn_load.setEnabled(not busy)
        self.btn_run_official.setEnabled(not busy)
        self.btn_run_quick.setEnabled(not busy)
        self.btn_stop.setEnabled(running)
        self.btn_view_details.setEnabled((not busy) and present)
        self.btn_view_details2.setEnabled((not busy) and present)
        self.btn_export_json.setEnabled((not busy) and present and bool(r2.get("raw")))
        self.btn_export_csv.setEnabled((not busy) and (bool(r2.get("captures")) or bool(r2.get("recovery_rows")) or self._artifact_exists("csv_captures", "r2_captures_official.csv")))
        self.btn_open_artifacts.setEnabled(True)
        self.btn_run_blind.setEnabled((not busy) and self._demo_case is not None and present)
        self.btn_reveal.setEnabled((not busy) and self._demo_blind_done and not self._demo_revealed)
        self.btn_reset_demo.setEnabled((not busy) and self._demo_blind_done)
        self.case_combo.setEnabled((not busy) and bool(self._demo_cases))
        self.btn_success_case.setEnabled((not busy) and any(c["kind"] == "demo" and c["role"] == "success" for c in self._demo_cases))
        self.btn_difficult_case.setEnabled((not busy) and any(c["kind"] == "demo" and c["role"] == "difficult" for c in self._demo_cases))
        self.btn_prov_json.setEnabled(self._artifact_exists("json", R2_ARTIFACT_NAME))
        self.btn_prov_folder.setEnabled(ARTIFACT_DIR.exists())

    def _artifact_path_for(self, key: str, fallback_name: str) -> Optional[Path]:
        r2 = self._display_r2
        art = r2.get("artifacts") or {}
        candidates = []
        if art.get(key):
            candidates.append(art.get(key))
        # quick-mode artifacts live under outputs/mentor_demo/quick/ with r2_quick_* names
        if r2.get("is_quick"):
            qd = ARTIFACT_DIR / "quick"
            candidates.append(qd / fallback_name.replace("r2_", "r2_quick_"))
            if "captures" in fallback_name:
                candidates.append(qd / "r2_quick_captures_quick.csv")
            candidates.append(qd / fallback_name)
        candidates.append(ARTIFACT_DIR / fallback_name)
        for cand in candidates:
            rp = resolve_path(cand)
            if rp is not None and rp.is_file():
                return rp
        return resolve_path(candidates[0]) if candidates else None

    def _artifact_exists(self, key: str, fallback_name: str) -> bool:
        p = self._artifact_path_for(key, fallback_name)
        return bool(p and p.is_file())

    def _open_artifact_key(self, key: str, fallback_name: str) -> None:
        rp = self._artifact_path_for(key, fallback_name)
        if rp is None or not rp.is_file():
            QMessageBox.information(
                self,
                "Artifact not available",
                f"The benchmark artifact is not on disk yet:\n{rp or (ARTIFACT_DIR / fallback_name)}\n\nRun the benchmark or load verified results first.",
            )
            return
        ArtifactPreviewDialog(rp, parent=self).exec()

    def _on_load_verified(self) -> None:
        self._display_mode = "official"
        self.reload_from_disk(display="official")
        self._set_prog_state("IDLE")
        self.prog_phase.setText("loaded verified artifact from disk")
        self.prog_message.setText(
            "Loaded verified results from outputs/mentor_demo/ (official artifact + requirements.json + R1 artifact)."
            if self._display_r2.get("present")
            else "No official artifact found yet — run RUN BENCHMARK or wait for the official R2 run to finish."
        )
        self._update_controls()
        self.data_changed.emit()

    def _on_view_details(self) -> None:
        if not self._display_r2.get("present"):
            QMessageBox.information(self, "No results yet", "No verified R2 results are loaded yet. Run the benchmark or load verified results first.")
            return
        build_detailed_results_dialog(self._display_r2, parent=self).exec()

    def _on_open_artifacts(self) -> None:
        if self._display_r2.get("is_quick") and (ARTIFACT_DIR / "quick").is_dir():
            open_folder_for(ARTIFACT_DIR / "quick", self)
        else:
            open_folder_for(ARTIFACT_DIR, self)

    def _on_export_json(self) -> None:
        r2 = self._display_r2
        if not r2.get("present") or not r2.get("raw"):
            QMessageBox.information(self, "Nothing to export", "No verified R2 artifact is loaded to export.")
            return
        default_dir = ARTIFACT_DIR / "ui" / "exports"
        default_dir.mkdir(parents=True, exist_ok=True)
        default_name = f"r2_export_{'quick' if r2.get('is_quick') else 'official'}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        fpath, _ = QFileDialog.getSaveFileName(self, "Export R2 artifact JSON", str(default_dir / default_name), "JSON files (*.json);;All Files (*.*)")
        if not fpath:
            return
        try:
            dest = self.export_artifact_json(fpath)
            QMessageBox.information(self, "Export complete", f"R2 artifact JSON exported to:\n{dest}")
        except Exception as exc:
            QMessageBox.warning(self, "Export failed", f"Could not export JSON:\n{exc}")

    def _on_export_csv(self) -> None:
        r2 = self._display_r2
        if not r2.get("present"):
            QMessageBox.information(self, "Nothing to export", "No verified R2 artifact is loaded to export.")
            return
        default_dir = ARTIFACT_DIR / "ui" / "exports"
        default_dir.mkdir(parents=True, exist_ok=True)
        default_name = f"r2_export_{'quick' if r2.get('is_quick') else 'official'}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        fpath, _ = QFileDialog.getSaveFileName(self, "Export R2 capture results CSV", str(default_dir / default_name), "CSV files (*.csv);;All Files (*.*)")
        if not fpath:
            return
        try:
            dest = self.export_artifact_csv(fpath)
            if dest is None:
                QMessageBox.information(self, "Nothing to export", "No per-capture CSV or capture rows are available to export.")
                return
            QMessageBox.information(self, "Export complete", f"R2 results CSV exported to:\n{dest}")
        except Exception as exc:
            QMessageBox.warning(self, "Export failed", f"Could not export CSV:\n{exc}")

    # -- export helpers (also used directly by tests) ------------------------
    def export_artifact_json(self, dest: Any) -> Optional[Path]:
        r2 = self._display_r2
        if not r2.get("present") or not r2.get("raw"):
            return None
        p = Path(str(dest))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(r2["raw"], indent=2, ensure_ascii=False, default=str), encoding="utf-8")
        return p

    def export_artifact_csv(self, dest: Any) -> Optional[Path]:
        r2 = self._display_r2
        if not r2.get("present"):
            return None
        p = Path(str(dest))
        p.parent.mkdir(parents=True, exist_ok=True)
        # Prefer the real per-capture CSV artifact generated by the benchmark
        csv_path = self._artifact_path_for("csv_captures", "r2_captures_official.csv")
        if csv_path is not None and csv_path.is_file():
            shutil.copyfile(str(csv_path), str(p))
            return p
        rows = r2.get("captures") or []
        if rows:
            fields = [
                "capture_id", "modulation", "snr_db", "predicted_modulation", "pred_1d", "pred_2d",
                "correct", "top3_correct", "crc_top1", "crc_topk", "payload_exact", "false_positive",
                "topk_winner", "topk_failed_reason", "latency_ms", "candidates_evaluated",
            ]
            with p.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                for row in rows:
                    writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fields})
            return p
        rec_rows = r2.get("recovery_rows") or []
        if rec_rows:
            fields = ["modulation", "total", "passed", "failed", "frame_not_found", "crc_rate", "payload_rate", "threshold", "pass"]
            with p.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
                writer.writeheader()
                for row in rec_rows:
                    writer.writerow({k: ("" if row.get(k) is None else row.get(k)) for k in fields})
            return p
        return None

    # ------------------------------------------------------------- provenance
    def _render_provenance(self) -> None:
        r2 = self._display_r2
        present = bool(r2.get("present"))
        prov = r2.get("provenance") or {}
        if not present:
            self.prov_banner.set_kind("warn")
            self.prov_banner.set_text("No R2 artifact loaded — provenance is NOT TESTED until the official run completes.")
            self.prov_grid.set_items([("Expected artifact", relpath(ARTIFACT_DIR / R2_ARTIFACT_NAME)), ("Run ID", "—"), ("Mode", "—")])
            self.prov_ckpt_label.setVisible(False)
            self.prov_ckpt_table.setVisible(False)
            self.limitations_label.setText("")
            self._render_artifact_list()
            return
        mode = str(r2.get("mode") or "unknown").upper()
        self.prov_banner.set_kind("warn" if r2.get("is_quick") else "ok")
        self.prov_banner.set_text(
            ("QUICK DIAGNOSTIC (not official evidence) — " if r2.get("is_quick") else "Verified official benchmark run — ")
            + f"run {r2.get('run_id') or '—'} · mode {mode} · generated {fmt_timestamp(r2.get('generated_at_utc'))}."
        )
        env = prov.get("environment") or {}
        hw = prov.get("hardware") or {}
        self.prov_grid.set_items([
            ("Run ID", str(r2.get("run_id") or "—")),
            ("Mode", mode + (" (quick diagnostic — not official)" if r2.get("is_quick") else " (official evidence)")),
            ("Generated (UTC)", fmt_timestamp(r2.get("generated_at_utc"))),
            ("Git commit / dirty", str(prov.get("git_commit") or "—")[:44] + (f" · dirty={prov.get('git_dirty')}" if prov.get("git_dirty") is not None else "")),
            ("Seed", str(prov.get("seed")) if prov.get("seed") is not None else "—"),
            ("Dataset hash", str(prov.get("dataset_hash") or "—")[:40]),
            ("Config hash", str(prov.get("config_hash") or "—")[:40]),
            ("Elapsed", f"{prov.get('elapsed_s')} s" if prov.get("elapsed_s") is not None else "—"),
            ("Started (UTC)", fmt_timestamp(prov.get("started_at_utc"))),
            ("Environment", " · ".join(f"{k}={v}" for k, v in env.items() if not isinstance(v, (dict, list))) or "—"),
            ("Hardware", " · ".join(f"{k}={v}" for k, v in hw.items() if not isinstance(v, (dict, list))) or "—"),
            ("Artifact path", relpath(r2.get("path"))),
        ])
        # Checkpoints
        ckpts = prov.get("checkpoints")
        if isinstance(ckpts, dict) and ckpts:
            self.prov_ckpt_label.setVisible(True)
            self.prov_ckpt_table.setVisible(True)
            self.prov_ckpt_table.setRowCount(len(ckpts))
            for i, (name, info) in enumerate(ckpts.items()):
                info = info if isinstance(info, dict) else {"value": info}
                self.prov_ckpt_table.setItem(i, 0, _make_item(name, T.CYAN, bold=True))
                self.prov_ckpt_table.setItem(i, 1, _make_item(info.get("path") or info.get("config_path") or "—", T.TEXT_SECONDARY))
                self.prov_ckpt_table.setItem(i, 2, _make_item(info.get("sha256") or "—", T.MONO))
            self.prov_ckpt_table.resizeColumnsToContents()
            self.prov_ckpt_table.setColumnWidth(0, max(150, self.prov_ckpt_table.columnWidth(0)))
            self.prov_ckpt_table.setColumnWidth(1, max(280, self.prov_ckpt_table.columnWidth(1)))
            h = self.prov_ckpt_table.horizontalHeader().height() + 8 + sum(max(28, min(44, self.prov_ckpt_table.rowHeight(r))) for r in range(self.prov_ckpt_table.rowCount()))
            self.prov_ckpt_table.setFixedHeight(min(max(h, 90), 320))
        else:
            self.prov_ckpt_label.setVisible(False)
            self.prov_ckpt_table.setVisible(False)
        self._render_artifact_list()
        lims = r2.get("limitations") or []
        self.limitations_label.setText(
            "Limitations reported by the run: " + " · ".join(str(x) for x in lims) if lims else "No limitations listed in the artifact."
        )
        integ = r2.get("integrity") or {}
        if integ.get("present"):
            n = len(integ.get("checks") or [])
            ok = sum(1 for c in integ.get("checks") or [] if c.get("status") == "VERIFIED")
            self.limitations_label.setText(
                self.limitations_label.text()
                + f"\nBlind-integrity audit: {ok}/{n} checks verified"
                + (f" · audit status: {integ.get('summary')}" if integ.get("summary") else "")
                + " (full table in Technical Evidence)."
            )

    def _render_artifact_list(self) -> None:
        # Clear previous artifact grid
        while self.prov_artifacts_grid.count():
            item = self.prov_artifacts_grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        r2 = self._display_r2
        art = r2.get("artifacts") or {}
        items: List[Tuple[str, str, str]] = []
        if isinstance(art, dict):
            for key in (
                "json", "csv_captures", "csv_accuracy_vs_snr", "csv_per_mod_recovery", "csv_topk_comparison", "csv_confusion_matrix",
                "png_accuracy_vs_snr", "png_confusion_matrix", "png_per_mod_crc", "png_crc_vs_snr", "png_topk_overall", "png_topk_per_mod",
                "evidence_success_json", "evidence_difficult_json", "evidence_success_png", "evidence_difficult_png",
                "dataset_manifest", "ground_truth", "blind_manifest",
            ):
                if art.get(key):
                    items.append((key, str(art[key]), "artifact"))
        if not items:
            self.prov_artifacts_label.setText("BENCHMARK ARTIFACTS ON DISK — none listed in the loaded artifact")
            return
        self.prov_artifacts_label.setText(f"BENCHMARK ARTIFACTS ON DISK — {len(items)} listed in the loaded artifact")
        for i, (key, rel, _kind) in enumerate(items):
            rp = resolve_path(rel)
            exists = bool(rp and rp.is_file())
            mark = QLabel("●" if exists else "○")
            mark.setStyleSheet(f"color: {T.GREEN if exists else T.TEXT_MUTED}; font-size: 11px; font-weight: 800;")
            self.prov_artifacts_grid.addWidget(mark, i, 0)
            lbl = QLabel(rel)
            lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lbl_color = T.TEXT if exists else T.TEXT_MUTED
            lbl.setStyleSheet(f"color: {lbl_color}; font-family: 'Consolas', monospace; font-size: 10px;")
            self.prov_artifacts_grid.addWidget(lbl, i, 1)
            if exists and r2.get("present"):
                btn = make_button("OPEN", "MiniBtn")
                btn.clicked.connect(lambda _=False, p=rp: ArtifactPreviewDialog(p, parent=self).exec())
                self.prov_artifacts_grid.addWidget(btn, i, 2)
            else:
                self.prov_artifacts_grid.addWidget(QLabel("missing"), i, 2)
        self.prov_artifacts_grid.setColumnStretch(1, 1)


def fmt_elapsed(value: Any) -> str:
    try:
        s = float(value)
    except (TypeError, ValueError):
        return "—"
    if s < 0:
        return "—"
    if s < 60:
        return f"{s:.1f} s"
    m = int(s // 60)
    sec = s - m * 60
    return f"{m}m {sec:04.1f}s"


def _is_num(x: Any) -> bool:
    try:
        float(x)
        return True
    except (TypeError, ValueError):
        return False
