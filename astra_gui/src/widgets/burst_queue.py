"""
ASTRA Burst Queue Table (R1 / R2).
Displays automatically detected RF bursts with Path A triage metrics and sequential/on-demand analysis controls.
"""

from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)


_STATUS_COLORS = {
    "QUEUED": "#ffbe0b",
    "RUNNING": "#00d2ff",
    "DONE": "#00f59b",
    "FAILED": "#ff0055",
}


class BurstQueueWidget(QWidget):
    """Table view of detected RF bursts queued for triage and full recovery."""

    analyze_burst_requested = Signal(dict)
    analyze_all_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._bursts: List[Dict[str, Any]] = []

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(6)

        # Toolbar
        bar = QHBoxLayout()
        self.count_lbl = QLabel("BURST QUEUE (0)")
        self.count_lbl.setStyleSheet("color: #00d2ff; font-weight: bold; font-size: 11px; letter-spacing: 1px;")
        bar.addWidget(self.count_lbl)
        bar.addStretch()

        self.btn_analyze_sel = QPushButton("ANALYZE SELECTED")
        self.btn_analyze_sel.clicked.connect(self._on_analyze_selected)
        bar.addWidget(self.btn_analyze_sel)

        self.btn_analyze_all = QPushButton("ANALYZE ALL QUEUED")
        self.btn_analyze_all.setStyleSheet(
            "QPushButton { background-color: #182b24; border: 1px solid #00f59b; color: #00f59b; "
            "border-radius: 4px; padding: 4px 10px; font-weight: bold; }"
            "QPushButton:hover { background-color: #00f59b; color: #0a0d14; }"
        )
        self.btn_analyze_all.clicked.connect(self.analyze_all_requested.emit)
        bar.addWidget(self.btn_analyze_all)

        self.btn_clear = QPushButton("CLEAR")
        self.btn_clear.clicked.connect(self.clear)
        bar.addWidget(self.btn_clear)
        layout.addLayout(bar)

        # Table
        self.table = QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels([
            "Burst ID",
            "Samples / Dur",
            "SNR (dB)",
            "CFO (Hz)",
            "Modulation (Conf.)",
            "Symbol Rate",
            "Triage (ms)",
            "Status",
        ])
        self.table.setSelectionBehavior(QTableWidget.SelectRows)
        self.table.setSelectionMode(QTableWidget.SingleSelection)
        self.table.setEditTriggers(QTableWidget.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        for col in (0, 2, 3, 6, 7):
            self.table.horizontalHeader().setSectionResizeMode(col, QHeaderView.ResizeToContents)
        self.table.cellDoubleClicked.connect(lambda row, _col: self._emit_row(row))
        layout.addWidget(self.table)

    def clear(self) -> None:
        self._bursts.clear()
        self.table.setRowCount(0)
        self.count_lbl.setText("BURST QUEUE (0)")

    def set_bursts(self, bursts: List[Dict[str, Any]]) -> None:
        self._bursts = list(bursts or [])
        self._refresh_table()

    def append_burst(self, burst: Dict[str, Any]) -> None:
        self._bursts.append(burst)
        row = self.table.rowCount()
        self.table.insertRow(row)
        self._populate_row(row, burst)
        self.count_lbl.setText(f"BURST QUEUE ({len(self._bursts)})")

    def get_queued_bursts(self) -> List[Dict[str, Any]]:
        return [b for b in self._bursts if b.get("status", "QUEUED") == "QUEUED"]

    def update_burst_status(self, burst_id: str, status: str) -> None:
        for row, b in enumerate(self._bursts):
            if b.get("burst_id") == burst_id:
                b["status"] = status
                item = self.table.item(row, 7)
                if item is not None:
                    item.setText(status)
                    item.setForeground(QColor(_STATUS_COLORS.get(status, "#9bb0cf")))
                break

    def update_burst_metrics(self, burst_id: str, **fields: Any) -> None:
        for row, b in enumerate(self._bursts):
            if b.get("burst_id") == burst_id:
                b.update(fields)
                self._populate_row(row, b)
                break

    def _populate_row(self, row: int, b: Dict[str, Any]) -> None:
        bid = str(b.get("burst_id", f"B-{row + 1:02d}"))
        n_samp = int(b.get("sample_count", len(b.get("samples", []))))
        dur_ms = float(b.get("duration_ms", 0.0))
        snr = float(b.get("snr_db", 0.0))
        cfo = float(b.get("cfo_hz", 0.0))
        mod = str(b.get("modulation", "UNKNOWN"))
        conf = float(b.get("confidence", 0.0))
        baud = float(b.get("symbol_rate_hz", 0.0))
        lat = float(b.get("latency_ms", 0.0))
        status = str(b.get("status", "QUEUED"))

        cells = [
            QTableWidgetItem(bid),
            QTableWidgetItem(f"{n_samp:,} ({dur_ms:.1f} ms)"),
            QTableWidgetItem(f"{snr:.1f}"),
            QTableWidgetItem(f"{cfo:+.1f}"),
            QTableWidgetItem(f"{mod} ({conf:.2f})"),
            QTableWidgetItem(f"{baud:,.1f} Bd" if baud > 0 else "—"),
            QTableWidgetItem(f"{lat:.0f}"),
            QTableWidgetItem(status),
        ]
        for col, item in enumerate(cells):
            item.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(row, col, item)
        cells[7].setForeground(QColor(_STATUS_COLORS.get(status, "#9bb0cf")))

    def _refresh_table(self) -> None:
        self.table.setRowCount(len(self._bursts))
        self.count_lbl.setText(f"BURST QUEUE ({len(self._bursts)})")
        for row, b in enumerate(self._bursts):
            self._populate_row(row, b)

        if self._bursts:
            self.table.selectRow(0)

    def _on_analyze_selected(self) -> None:
        row = self.table.currentRow()
        if row >= 0:
            self._emit_row(row)

    def _emit_row(self, row: int) -> None:
        if 0 <= row < len(self._bursts):
            self.analyze_burst_requested.emit(self._bursts[row])
