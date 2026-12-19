"""Shared widgets, formatting helpers and evidence dialogs for the Mentor workspace."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from PySide6.QtCore import QSize, Qt, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFont, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSplitter,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from . import tokens as T
from .fonts import ensure_app_fonts

# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

DASH = "—"


def fmt_hz(value: Any) -> str:
    v = _to_float(value)
    if v is None:
        return DASH
    av = abs(v)
    if av >= 1e9:
        return f"{v / 1e9:.4f} GHz"
    if av >= 1e6:
        return f"{v / 1e6:.4f} MHz"
    if av >= 1e3:
        return f"{v / 1e3:.2f} kHz"
    return f"{v:.1f} Hz"


def fmt_rate(value: Any) -> str:
    """Sample/burst rates: prefer kHz for SDR-scale sample rates."""
    v = _to_float(value)
    if v is None:
        return DASH
    av = abs(v)
    if av >= 1e6:
        return f"{v / 1e6:.3f} MS/s"
    if av >= 1e3:
        return f"{v / 1e3:.3f} kS/s"
    return f"{v:.0f} S/s"


def fmt_baud(value: Any) -> str:
    v = _to_float(value)
    if v is None or v <= 0:
        return DASH
    if v >= 1e6:
        return f"{v / 1e6:.3f} MBd"
    if v >= 1e3:
        return f"{v / 1e3:.2f} kBd"
    return f"{v:.1f} Bd"


def fmt_ms(value: Any, digits: int = 1) -> str:
    v = _to_float(value)
    if v is None:
        return DASH
    av = abs(v)
    if av >= 1000:
        return f"{v / 1000:.2f} s"
    if av < 1:
        return f"{v:.2f} ms"
    return f"{v:.{digits}f} ms"


def fmt_s(value: Any, digits: int = 3) -> str:
    v = _to_float(value)
    if v is None:
        return DASH
    av = abs(v)
    if av < 0.001:
        return f"{v * 1e6:.1f} µs"
    if av < 1:
        return f"{v * 1000:.1f} ms"
    if av < 60:
        return f"{v:.{digits}f} s"
    return f"{int(v // 60)}m {v % 60:.1f}s"


def fmt_int(value: Any) -> str:
    v = _to_float(value)
    if v is None:
        return DASH
    return f"{int(round(v)):,}"


def fmt_num(value: Any, digits: int = 2) -> str:
    v = _to_float(value)
    if v is None:
        return DASH
    return f"{v:.{digits}f}"


def fmt_pct(value: Any, digits: int = 1) -> str:
    """Accepts percent already (0..100) or a 0..1 fraction."""
    v = _to_float(value)
    if v is None:
        return DASH
    if 0.0 <= v <= 1.0:
        v = v * 100.0
    return f"{v:.{digits}f}%"


def fmt_conf(value: Any) -> str:
    v = _to_float(value)
    if v is None:
        return DASH
    if 0.0 <= v <= 1.0:
        return f"{v * 100:.1f}%"
    return f"{v:.1f}%"


def fmt_timestamp(value: Any) -> str:
    if value is None or value == "":
        return DASH
    if isinstance(value, (int, float)):
        try:
            if value > 1e12:
                value = value / 1000.0
            dt = datetime.fromtimestamp(float(value), tz=timezone.utc)
            return dt.strftime("%Y-%m-%d %H:%M:%S UTC")
        except Exception:
            return str(value)
    s = str(value).strip()
    if not s:
        return DASH
    try:
        isoz = s.replace("Z", "+00:00")
        dt = datetime.fromisoformat(isoz)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt = dt.astimezone(timezone.utc)
        return dt.strftime("%Y-%m-%d %H:%M:%S UTC")
    except Exception:
        return s


def _to_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


def truncate(text: str, limit: int = 160) -> str:
    s = str(text or "")
    if len(s) <= limit:
        return s
    return s[: limit - 1].rstrip() + "…"


# ---------------------------------------------------------------------------
# Stylesheet
# ---------------------------------------------------------------------------

def mentor_stylesheet() -> str:
    """Workspace-specific Qt stylesheet built on the existing ASTRA dark palette."""
    return f"""
    QMainWindow, QDialog, QWidget#MentorRoot, QWidget#MentorPage {{
        background-color: {T.BG_DEEP};
        color: {T.TEXT};
        font-family: 'Segoe UI', 'Inter', sans-serif;
        font-size: 12px;
    }}
    QWidget#MentorHeader {{
        background-color: #0c131d;
        border-bottom: 1px solid {T.BORDER};
    }}
    QLabel {{ background: transparent; color: {T.TEXT}; }}
    QLabel#MentorTitle {{ color: {T.TEXT}; font-size: 19px; font-weight: 800; letter-spacing: 1px; }}
    QLabel#MentorSubtitle {{ color: {T.TEXT_SECONDARY}; font-size: 11px; letter-spacing: 1px; }}
    QLabel#SectionTitle {{ color: {T.CYAN}; font-size: 13px; font-weight: 800; letter-spacing: 1px; }}
    QLabel#SectionHint {{ color: {T.TEXT_MUTED}; font-size: 11px; }}
    QLabel#Muted {{ color: {T.TEXT_MUTED}; font-size: 11px; }}
    QLabel#Secondary {{ color: {T.TEXT_SECONDARY}; font-size: 11px; }}
    QLabel#MetricValue {{ color: {T.TEXT}; font-size: 18px; font-weight: 800; }}
    QLabel#MetricLabel {{ color: {T.TEXT_MUTED}; font-size: 10px; font-weight: 700; letter-spacing: 1px; }}
    QLabel#KeyLabel {{ color: {T.TEXT_MUTED}; font-size: 10px; font-weight: 700; letter-spacing: 0.5px; }}
    QLabel#ValueLabel {{ color: {T.TEXT}; font-size: 12px; }}

    QFrame#MentorCard {{
        background-color: {T.BG_PANEL};
        border: 1px solid {T.BORDER};
        border-radius: 7px;
    }}
    QFrame#InnerCard {{
        background-color: #0f141d;
        border: 1px solid #1e2a3d;
        border-radius: 6px;
    }}
    QFrame#StatTile {{
        background-color: #0f141d;
        border: 1px solid #1e2a3d;
        border-radius: 6px;
    }}
    QFrame#Banner {{
        background-color: #101a26;
        border: 1px solid {T.BORDER_BRIGHT};
        border-radius: 6px;
    }}
    QFrame#BannerWarn {{
        background-color: #241b0d;
        border: 1px solid #7a5a12;
        border-radius: 6px;
    }}
    QFrame#BannerError {{
        background-color: #251018;
        border: 1px solid #7a1733;
        border-radius: 6px;
    }}
    QFrame#BannerOk {{
        background-color: #0d211a;
        border: 1px solid #0d6b4a;
        border-radius: 6px;
    }}

    QScrollArea {{ border: none; background: transparent; }}
    QScrollArea > QWidget > QWidget {{ background: transparent; }}
    QScrollBar:vertical {{
        border: none; background: {T.BG_DEEP}; width: 9px; margin: 0;
    }}
    QScrollBar::handle:vertical {{ background: {T.BORDER}; min-height: 24px; border-radius: 4px; }}
    QScrollBar::handle:vertical:hover {{ background: {T.CYAN}; }}
    QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
    QScrollBar:horizontal {{ border: none; background: {T.BG_DEEP}; height: 9px; margin: 0; }}
    QScrollBar::handle:horizontal {{ background: {T.BORDER}; min-width: 24px; border-radius: 4px; }}
    QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0px; }}

    QTabWidget::pane {{
        border: 1px solid {T.BORDER};
        background-color: {T.BG_DEEP};
        border-radius: 5px;
        top: -1px;
    }}
    QTabBar::tab {{
        background: #0c121b;
        color: {T.TEXT_SECONDARY};
        padding: 9px 18px;
        border: 1px solid {T.BORDER};
        border-bottom: none;
        border-top-left-radius: 5px;
        border-top-right-radius: 5px;
        margin-right: 3px;
        font-weight: 700;
        font-size: 11px;
        letter-spacing: 0.5px;
    }}
    QTabBar::tab:selected {{
        background: {T.BG_PANEL};
        color: {T.CYAN};
        border-bottom: 2px solid {T.CYAN};
    }}
    QTabBar::tab:hover:!selected {{ color: {T.TEXT}; background: {T.BG_SURFACE}; }}

    QPushButton {{
        background-color: {T.BG_SURFACE};
        border: 1px solid {T.BORDER};
        border-radius: 4px;
        padding: 6px 13px;
        color: {T.TEXT};
        font-weight: 600;
        font-size: 11px;
    }}
    QPushButton:hover {{ background-color: {T.BG_ELEVATED}; border: 1px solid {T.CYAN}; color: {T.CYAN_GLOW}; }}
    QPushButton:pressed {{ background-color: {T.BG_DEEP}; }}
    QPushButton:disabled {{ color: #52627c; background-color: #111823; border: 1px solid #1c2638; }}

    QPushButton#PrimaryBtn {{
        background-color: #004b66; border: 1px solid {T.CYAN}; color: #ffffff; font-weight: 700;
    }}
    QPushButton#PrimaryBtn:hover {{ background-color: #007799; color: #ffffff; }}
    QPushButton#RunBtn {{
        background-color: #063a2c; border: 1px solid {T.GREEN}; color: {T.GREEN}; font-weight: 800;
    }}
    QPushButton#RunBtn:hover {{ background-color: {T.GREEN}; color: #04130d; }}
    QPushButton#DangerBtn {{
        background-color: #38121f; border: 1px solid {T.RED}; color: #ff88a3; font-weight: 700;
    }}
    QPushButton#DangerBtn:hover {{ background-color: {T.RED}; color: #ffffff; }}
    QPushButton#WarnBtn {{
        background-color: #2b2109; border: 1px solid {T.AMBER}; color: {T.AMBER}; font-weight: 700;
    }}
    QPushButton#WarnBtn:hover {{ background-color: {T.AMBER}; color: #14100a; }}
    QPushButton#MiniBtn {{
        padding: 3px 9px; font-size: 10px; font-weight: 700;
        background-color: #12202c; border: 1px solid #2b4b63; color: {T.CYAN};
    }}
    QPushButton#MiniBtn:hover {{ background-color: {T.CYAN}; color: #041018; }}
    QPushButton#GhostBtn {{
        background-color: transparent; border: 1px solid {T.BORDER}; color: {T.TEXT_SECONDARY};
    }}
    QPushButton#GhostBtn:hover {{ border-color: {T.CYAN}; color: {T.CYAN}; background-color: #0f1a26; }}

    QTableWidget, QTableView {{
        background-color: #0f141d;
        alternate-background-color: #0c1119;
        gridline-color: #1c2738;
        border: 1px solid {T.BORDER};
        border-radius: 4px;
        color: {T.TEXT};
        selection-background-color: #173246;
        selection-color: {T.CYAN_GLOW};
        outline: none;
    }}
    QHeaderView::section {{
        background-color: {T.BG_SURFACE};
        color: {T.TEXT_SECONDARY};
        padding: 6px 8px;
        border: none;
        border-right: 1px solid {T.BORDER};
        border-bottom: 1px solid {T.BORDER};
        font-weight: 700;
        font-size: 10px;
    }}
    QTableWidget::item {{ padding: 4px 6px; }}
    QTableCornerButton::section {{ background-color: {T.BG_SURFACE}; border: none; }}

    QComboBox, QLineEdit {{
        background-color: {T.BG_SURFACE};
        color: {T.TEXT};
        border: 1px solid {T.BORDER};
        border-radius: 4px;
        padding: 5px 9px;
        font-size: 11px;
        min-height: 18px;
    }}
    QComboBox:hover, QLineEdit:hover {{ border-color: {T.BORDER_BRIGHT}; }}
    QComboBox:focus, QLineEdit:focus {{ border-color: {T.CYAN}; }}
    QComboBox::drop-down {{ border: none; width: 20px; }}
    QComboBox QAbstractItemView {{
        background-color: #10141d;
        color: {T.TEXT};
        border: 1px solid {T.CYAN};
        selection-background-color: {T.BG_ELEVATED};
        selection-color: {T.CYAN};
    }}
    QCheckBox {{ color: {T.TEXT_SECONDARY}; font-size: 11px; spacing: 6px; }}

    QProgressBar {{
        background-color: #0c121b;
        border: 1px solid {T.BORDER};
        border-radius: 4px;
        text-align: center;
        color: {T.TEXT};
        font-size: 10px;
        font-weight: 700;
        min-height: 16px;
    }}
    QProgressBar::chunk {{ background-color: {T.CYAN}; border-radius: 3px; }}

    QPlainTextEdit, QTextBrowser {{
        background-color: #0b1018;
        color: {T.MONO};
        border: 1px solid {T.BORDER};
        border-radius: 4px;
        font-family: 'Consolas', 'Cascadia Mono', monospace;
        font-size: 11px;
    }}
    QTreeWidget, QListWidget {{
        background-color: #0f141d;
        alternate-background-color: #0c1119;
        border: 1px solid {T.BORDER};
        border-radius: 4px;
        color: {T.TEXT};
        outline: none;
    }}
    QTreeWidget::item:selected, QListWidget::item:selected {{
        background-color: #173246; color: {T.CYAN_GLOW};
    }}
    QSplitter::handle {{ background-color: {T.BORDER}; }}
    QToolTip {{
        background-color: {T.BG_ELEVATED};
        color: {T.TEXT};
        border: 1px solid {T.CYAN};
        border-radius: 4px;
        padding: 6px;
        font-size: 11px;
    }}
    """


def apply_mentor_style(widget: QWidget) -> None:
    ensure_app_fonts()
    widget.setStyleSheet(mentor_stylesheet())


# ---------------------------------------------------------------------------
# Small reusable widgets
# ---------------------------------------------------------------------------

class StatusBadge(QLabel):
    """Colored pill showing status text + glyph."""

    def __init__(self, status: str = "NOT TESTED", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self.set_status(status)

    def set_status(self, status: str, text: Optional[str] = None) -> None:
        s = str(status or "NOT TESTED").upper().strip()
        if s not in T.STATUS_COLORS:
            s = "NOT TESTED"
        self._status = s
        display = text if text is not None else T.status_text(s)
        self.setText(display)
        self.setStyleSheet(T.status_badge_style(s))


class TypeBadge(QLabel):
    """Badge for source classification (LIVE SDR / RECORDED OTA / SYNTHETIC)."""

    _COLORS = {
        "LIVE SDR": T.GREEN,
        "RECORDED OTA REPLAY": T.CYAN,
        "SYNTHETIC TEST CAPTURE": T.AMBER,
        "IQ FILE": T.BLUE,
        "WAV FILE": T.VIOLET,
        "SIGMF CAPTURE": T.CYAN,
        "UNKNOWN": T.TEXT_MUTED,
    }

    def __init__(self, label: str = "UNKNOWN", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setAlignment(Qt.AlignCenter)
        self.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self.set_type(label)

    def set_type(self, label: str) -> None:
        text = str(label or "UNKNOWN").upper().strip()
        color = T.TEXT_MUTED
        for key, val in self._COLORS.items():
            if key in text:
                color = val
                break
        self.setText(text)
        self.setStyleSheet(
            f"QLabel {{ background-color: {color}1f; color: {color}; border: 1px solid {color}; "
            f"border-radius: 9px; padding: 2px 9px; font-weight: 800; font-size: 10px; letter-spacing: 0.5px; }}"
        )


class StatTile(QFrame):
    """Compact metric tile: label, large value, caption."""

    def __init__(self, label: str, value: str = DASH, caption: str = "",
                 accent: str = T.CYAN, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("StatTile")
        self.setMinimumWidth(118)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 9, 12, 9)
        lay.setSpacing(2)
        self.lbl_label = QLabel(str(label).upper())
        self.lbl_label.setObjectName("MetricLabel")
        self.lbl_label.setStyleSheet(f"color: {T.TEXT_MUTED}; font-size: 10px; font-weight: 700; letter-spacing: 1px;")
        lay.addWidget(self.lbl_label)
        self.lbl_value = QLabel(str(value))
        self.lbl_value.setStyleSheet(f"color: {accent}; font-size: 19px; font-weight: 800;")
        self.lbl_value.setTextInteractionFlags(Qt.TextSelectableByMouse)
        lay.addWidget(self.lbl_value)
        self.lbl_caption = QLabel(str(caption))
        self.lbl_caption.setWordWrap(True)
        self.lbl_caption.setStyleSheet(f"color: {T.TEXT_MUTED}; font-size: 10px;")
        lay.addWidget(self.lbl_caption)
        self._accent = accent

    def set_value(self, value: str, caption: Optional[str] = None, accent: Optional[str] = None) -> None:
        self.lbl_value.setText(str(value))
        if caption is not None:
            self.lbl_caption.setText(str(caption))
        if accent:
            self._accent = accent
            self.lbl_value.setStyleSheet(f"color: {accent}; font-size: 19px; font-weight: 800;")


class KeyValueGrid(QWidget):
    """Two-column read-only key/value evidence grid."""

    def __init__(self, items: Optional[Sequence[Tuple[str, Any]]] = None,
                 columns: int = 1, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._columns = max(1, int(columns))
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(18)
        self._grid.setVerticalSpacing(7)
        self._labels: List[Any] = []
        self._rows: List[str] = []
        self._values: List[Any] = []
        if items:
            self.set_items(items)

    def set_items(self, items: Sequence[Tuple[str, Any]]) -> None:
        self._clear()
        rows = list(items)
        per_col = self._columns
        for idx, (key, value) in enumerate(rows):
            col_pair = idx % per_col
            row = idx // per_col
            key_lbl = QLabel(str(key).upper())
            key_lbl.setObjectName("KeyLabel")
            key_lbl.setStyleSheet(f"color: {T.TEXT_MUTED}; font-size: 10px; font-weight: 700; letter-spacing: 0.5px;")
            key_lbl.setAlignment(Qt.AlignLeft | Qt.AlignTop)
            val_lbl = QLabel(DASH if value is None else str(value))
            val_lbl.setObjectName("ValueLabel")
            val_lbl.setStyleSheet(f"color: {T.TEXT}; font-size: 12px;")
            val_lbl.setWordWrap(True)
            val_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            col = col_pair * 2
            self._grid.addWidget(key_lbl, row * 2, col)
            self._grid.addWidget(val_lbl, row * 2 + 1, col)
            self._labels.extend([key_lbl, val_lbl])
            self._rows.append(str(key))
            self._values.append(value)
        for c in range(self._columns):
            self._grid.setColumnStretch(c * 2, 1)

    def _clear(self) -> None:
        while self._grid.count():
            item = self._grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._labels = []
        self._rows = []
        self._values = []

    def values(self) -> Dict[str, Any]:
        return dict(zip(self._rows, self._values))


class Banner(QFrame):
    """Inline message banner with optional action button."""

    def __init__(self, text: str = "", kind: str = "info", parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName({"warn": "BannerWarn", "error": "BannerError", "ok": "BannerOk"}.get(kind, "Banner"))
        lay = QHBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(10)
        self.lbl = QLabel(text)
        self.lbl.setWordWrap(True)
        self.lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.lbl.setStyleSheet(f"color: {T.TEXT}; font-size: 11px;")
        lay.addWidget(self.lbl, 1)
        self._layout = lay

    def set_text(self, text: str) -> None:
        self.lbl.setText(str(text))

    def set_kind(self, kind: str) -> None:
        self.setObjectName({"warn": "BannerWarn", "error": "BannerError", "ok": "BannerOk"}.get(kind, "Banner"))
        self.style().unpolish(self)
        self.style().polish(self)

    def add_button(self, text: str, role: str = "MiniBtn") -> QPushButton:
        btn = QPushButton(text)
        btn.setObjectName(role)
        btn.setCursor(Qt.PointingHandCursor)
        self._layout.addWidget(btn)
        return btn


def make_section_header(title: str, hint: str = "", right_widget: Optional[QWidget] = None) -> QWidget:
    w = QWidget()
    lay = QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(10)
    col = QVBoxLayout()
    col.setContentsMargins(0, 0, 0, 0)
    col.setSpacing(2)
    lbl = QLabel(title)
    lbl.setObjectName("SectionTitle")
    col.addWidget(lbl)
    if hint:
        hint_lbl = QLabel(hint)
        hint_lbl.setObjectName("SectionHint")
        hint_lbl.setWordWrap(True)
        col.addWidget(hint_lbl)
    lay.addLayout(col, 1)
    if right_widget is not None:
        lay.addWidget(right_widget, 0, Qt.AlignTop)
    return w


class Card(QFrame):
    """Panel card with optional title row and body layout."""

    def __init__(self, title: str = "", hint: str = "", parent: Optional[QWidget] = None,
                 margins: Tuple[int, int, int, int] = (14, 12, 14, 14), spacing: int = 10):
        super().__init__(parent)
        self.setObjectName("MentorCard")
        self._vbox = QVBoxLayout(self)
        self._vbox.setContentsMargins(*margins)
        self._vbox.setSpacing(spacing)
        self.header: Optional[QWidget] = None
        self.title_label: Optional[QLabel] = None
        self.body = QWidget()
        self.body_layout = QVBoxLayout(self.body)
        self.body_layout.setContentsMargins(0, 0, 0, 0)
        self.body_layout.setSpacing(8)
        self._header_row: Optional[QHBoxLayout] = None
        if title:
            self.set_title(title, hint)
        self._vbox.addWidget(self.body, 1)

    def set_title(self, title: str, hint: str = "", right_widget: Optional[QWidget] = None) -> None:
        if self.header is not None:
            self._vbox.removeWidget(self.header)
            self.header.deleteLater()
        header = QWidget()
        hlay = QHBoxLayout(header)
        hlay.setContentsMargins(0, 0, 0, 0)
        hlay.setSpacing(10)
        col = QVBoxLayout()
        col.setContentsMargins(0, 0, 0, 0)
        col.setSpacing(2)
        self.title_label = QLabel(title)
        self.title_label.setObjectName("SectionTitle")
        col.addWidget(self.title_label)
        if hint:
            hint_lbl = QLabel(hint)
            hint_lbl.setObjectName("SectionHint")
            hint_lbl.setWordWrap(True)
            col.addWidget(hint_lbl)
        hlay.addLayout(col, 1)
        if right_widget is not None:
            hlay.addWidget(right_widget, 0, Qt.AlignTop)
        self.header = header
        self._vbox.insertWidget(0, header)

    def add_widget(self, widget: QWidget, stretch: int = 0) -> None:
        self.body_layout.addWidget(widget, stretch)

    def add_layout(self, layout) -> None:
        self.body_layout.addLayout(layout)

    def add_row(self, *widgets, spacing: int = 8, stretch_last: bool = False) -> QHBoxLayout:
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(spacing)
        for i, w in enumerate(widgets):
            if w is None:
                row.addStretch(1)
            else:
                row.addWidget(w, 1 if (stretch_last and i == len(widgets) - 1) else 0)
        self.body_layout.addLayout(row)
        return row

    def add_stretch(self) -> None:
        self.body_layout.addStretch(1)


def scroll_page(inner: Optional[QWidget] = None) -> Tuple[QScrollArea, QWidget, QVBoxLayout]:
    """Creates a transparent, vertically scrollable page container."""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFrameShape(QFrame.NoFrame)
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    page = inner or QWidget()
    page.setObjectName("MentorPage")
    area.setWidget(page)
    layout = QVBoxLayout(page)
    layout.setContentsMargins(16, 14, 16, 18)
    layout.setSpacing(14)
    return area, page, layout


def make_button(text: str, role: str = "", tooltip: str = "") -> QPushButton:
    btn = QPushButton(text)
    if role:
        btn.setObjectName(role)
    btn.setCursor(Qt.PointingHandCursor)
    if tooltip:
        btn.setToolTip(tooltip)
    return btn


def make_splitter(orientation: Qt.Orientation = Qt.Horizontal) -> QSplitter:
    sp = QSplitter(orientation)
    sp.setChildrenCollapsible(False)
    sp.setHandleWidth(5)
    return sp


# ---------------------------------------------------------------------------
# Path / artifact helpers
# ---------------------------------------------------------------------------

def repo_root() -> Path:
    """Repository root (folder that contains astra_gui, phase2, outputs, ...)."""
    return Path(__file__).resolve().parents[3]


def resolve_path(path: Any, base: Optional[Path] = None) -> Optional[Path]:
    if path is None:
        return None
    try:
        p = Path(str(path))
    except Exception:
        return None
    if p.is_absolute():
        return p
    root = base or repo_root()
    candidate = root / p
    return candidate


def open_path_external(path: Any, parent: Optional[QWidget] = None) -> bool:
    """Opens a file or folder with the OS default handler. Returns success."""
    p = resolve_path(path)
    if p is None or not p.exists():
        if parent is not None:
            QMessageBox.information(parent, "Not available", f"Path does not exist yet:\n{path}")
        return False
    try:
        ok = QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))
        if ok:
            return True
    except Exception:
        pass
    # Fallback for Windows / headless environments
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(p))  # type: ignore[attr-defined]
            return True
        subprocess.Popen(["xdg-open", str(p)])
        return True
    except Exception:
        if parent is not None:
            QMessageBox.information(parent, "Open externally", f"Could not launch the OS handler.\nPath:\n{p}")
        return False


def open_folder_for(path: Any, parent: Optional[QWidget] = None) -> bool:
    p = resolve_path(path)
    if p is None:
        if parent is not None:
            QMessageBox.information(parent, "Not available", "No artifact path is available for this item.")
        return False
    folder = p if p.is_dir() else p.parent
    if not folder.exists():
        # Walk up to the nearest existing parent
        parent_dir = folder.parent
        while not parent_dir.exists() and parent_dir != parent_dir.parent:
            parent_dir = parent_dir.parent
        folder = parent_dir if parent_dir.exists() else folder
    return open_path_external(folder, parent)


def read_text_preview(path: Path, limit: int = 350_000) -> Tuple[str, bool]:
    """Reads a text file preview; returns (text, truncated)."""
    try:
        raw = path.read_bytes()
    except Exception as exc:
        return f"Could not read file: {exc}", False
    truncated = len(raw) > limit
    raw = raw[:limit]
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        text = raw.decode("utf-8", errors="replace")
    if truncated:
        text += f"\n\n… [preview truncated at {limit:,} bytes; open externally for the full file]"
    return text, truncated


def pretty_json_text(path: Path, limit: int = 400_000) -> Tuple[str, bool]:
    try:
        raw = path.read_text(encoding="utf-8")
    except Exception as exc:
        return f"Could not read JSON: {exc}", False
    try:
        data = json.loads(raw)
        text = json.dumps(data, indent=2, ensure_ascii=False, default=str)
    except Exception:
        text = raw
    truncated = len(text) > limit
    if truncated:
        text = text[:limit] + f"\n\n… [preview truncated at {limit:,} chars; open externally for the full JSON]"
    return text, truncated


def _read_csv_rows(path: Path, max_rows: int = 400) -> Tuple[List[str], List[List[str]], int]:
    headers: List[str] = []
    rows: List[List[str]] = []
    total = 0
    try:
        with path.open("r", encoding="utf-8", newline="", errors="replace") as fh:
            reader = csv.reader(fh)
            for idx, row in enumerate(reader):
                if idx == 0:
                    headers = [str(c) for c in row]
                else:
                    total += 1
                    if len(rows) < max_rows:
                        rows.append([str(c) for c in row])
    except Exception:
        return [], [], 0
    return headers, rows, total


# ---------------------------------------------------------------------------
# Artifact preview dialog (JSON / CSV / PNG / markdown / text)
# ---------------------------------------------------------------------------

class ArtifactPreviewDialog(QDialog):
    """In-app viewer for a single evidence artifact (JSON, CSV, PNG, text)."""

    def __init__(self, path: Any, parent: Optional[QWidget] = None,
                 title: Optional[str] = None, subtitle: Optional[str] = None):
        super().__init__(parent)
        apply_mentor_style(self)
        self._path = resolve_path(path)
        self.setWindowTitle(f"Evidence — {self._path.name if self._path else str(path)}")
        self.resize(1040, 760)
        self.setMinimumSize(720, 520)

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        header = QHBoxLayout()
        col = QVBoxLayout()
        col.setSpacing(2)
        lbl_title = QLabel(title or (self._path.name if self._path else str(path)))
        lbl_title.setStyleSheet(f"color: {T.TEXT}; font-size: 16px; font-weight: 800;")
        lbl_title.setWordWrap(True)
        col.addWidget(lbl_title)
        sub = subtitle or (str(self._path) if self._path else "Artifact not available")
        lbl_sub = QLabel(sub)
        lbl_sub.setObjectName("Muted")
        lbl_sub.setWordWrap(True)
        lbl_sub.setTextInteractionFlags(Qt.TextSelectableByMouse)
        col.addWidget(lbl_sub)
        header.addLayout(col, 1)
        root.addLayout(header)

        exists = bool(self._path and self._path.is_file())
        if not exists:
            banner = Banner(
                f"Artifact is not available yet at:\n{self._path or path}\n"
                "It will be shown automatically once the producing run completes.",
                kind="warn",
            )
            root.addWidget(banner)
        else:
            kind = self._detect_kind(self._path)
            preview = self._build_preview(kind)
            root.addWidget(preview, 1)

        bottom = QHBoxLayout()
        bottom.addStretch(1)
        if self._path is not None:
            btn_folder = make_button("OPEN FOLDER", "GhostBtn")
            btn_folder.clicked.connect(lambda: open_folder_for(self._path, self))
            bottom.addWidget(btn_folder)
            btn_ext = make_button("OPEN EXTERNALLY", "GhostBtn")
            btn_ext.setEnabled(exists)
            btn_ext.clicked.connect(lambda: open_path_external(self._path, self))
            bottom.addWidget(btn_ext)
        btn_close = make_button("CLOSE", "PrimaryBtn")
        btn_close.clicked.connect(self.accept)
        bottom.addWidget(btn_close)
        root.addLayout(bottom)

    @staticmethod
    def _detect_kind(path: Path) -> str:
        suffix = path.suffix.lower()
        if suffix in {".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"}:
            return "image"
        if suffix in {".json", ".sigmf-meta"}:
            return "json"
        if suffix == ".csv":
            return "csv"
        if suffix in {".md", ".txt", ".log", ".yaml", ".yml"}:
            return "text"
        return "other"

    def _build_preview(self, kind: str) -> QWidget:
        assert self._path is not None
        if kind == "image":
            scroll = QScrollArea()
            scroll.setWidgetResizable(True)
            lbl = QLabel()
            lbl.setAlignment(Qt.AlignCenter)
            pix = QPixmap(str(self._path))
            if pix.isNull():
                lbl.setText(f"Could not decode image: {self._path}")
            else:
                max_w = 980
                if pix.width() > max_w:
                    pix = pix.scaledToWidth(max_w, Qt.SmoothTransformation)
                lbl.setPixmap(pix)
            scroll.setWidget(lbl)
            return scroll
        if kind == "csv":
            headers, rows, total = _read_csv_rows(self._path)
            if not headers and not rows:
                tb = QTextBrowser()
                tb.setPlainText(read_text_preview(self._path)[0])
                return tb
            wrap = QWidget()
            lay = QVBoxLayout(wrap)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(6)
            tbl = QTableWidget(len(rows), len(headers))
            tbl.setHorizontalHeaderLabels(headers)
            for r, row in enumerate(rows):
                for c in range(len(headers)):
                    val = row[c] if c < len(row) else ""
                    item = QTableWidgetItem(val)
                    item.setFlags(item.flags() & ~Qt.ItemIsEditable)
                    tbl.setItem(r, c, item)
            tbl.resizeColumnsToContents()
            tbl.verticalHeader().setVisible(False)
            tbl.setAlternatingRowColors(True)
            lay.addWidget(tbl, 1)
            if total > len(rows):
                note = QLabel(f"Showing first {len(rows):,} of {total:,} CSV rows — open externally for the full table.")
                note.setObjectName("Muted")
                lay.addWidget(note)
            return wrap
        if kind == "json":
            text, _trunc = pretty_json_text(self._path)
        else:
            text, _trunc = read_text_preview(self._path)
        tb = QPlainTextEdit()
        tb.setReadOnly(True)
        tb.setPlainText(text)
        tb.setLineWrapMode(QPlainTextEdit.NoWrap)
        return tb


def build_artifact_preview(path: Any, parent: Optional[QWidget] = None,
                           title: Optional[str] = None, subtitle: Optional[str] = None) -> ArtifactPreviewDialog:
    return ArtifactPreviewDialog(path, parent=parent, title=title, subtitle=subtitle)


# ---------------------------------------------------------------------------
# Requirement evidence inspect dialog
# ---------------------------------------------------------------------------

class EvidenceInspectDialog(QDialog):
    """Shows the official requirement, measured result and the actual evidence.

    The dialog never fabricates content: the Artifact tab renders the real file
    referenced by the requirement (or a clear 'not generated yet' notice), and
    the Files tab lists exact paths with availability markers.
    """

    def __init__(self, req: Dict[str, Any], parent: Optional[QWidget] = None):
        super().__init__(parent)
        apply_mentor_style(self)
        self.req = req or {}
        self._req_id = str(self.req.get("id", "REQ"))
        self._title = str(self.req.get("title", "Requirement"))
        self.setWindowTitle(f"{self._req_id} — {self._title} — Evidence")
        self.resize(1060, 780)
        self.setMinimumSize(760, 540)

        inspect = self.req.get("inspect") or {}
        evidence_paths = [str(p) for p in (self.req.get("evidence_paths") or []) if p]
        artifact = inspect.get("artifact")
        primary_artifact: Optional[Path] = None
        candidates: List[Any] = []
        if artifact:
            candidates.append(artifact)
        candidates.extend(evidence_paths)
        for cand in candidates:
            rp = resolve_path(cand)
            if rp is not None and rp.is_file():
                primary_artifact = rp
                break
        if primary_artifact is None and candidates:
            primary_artifact = resolve_path(candidates[0])
        self._primary_artifact = primary_artifact

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Header
        header = QHBoxLayout()
        header.setSpacing(12)
        col = QVBoxLayout()
        col.setSpacing(3)
        id_lbl = QLabel(self._req_id)
        id_lbl.setStyleSheet(f"color: {T.CYAN}; font-size: 11px; font-weight: 800; letter-spacing: 1px;")
        col.addWidget(id_lbl)
        title_lbl = QLabel(self._title)
        title_lbl.setStyleSheet(f"color: {T.TEXT}; font-size: 17px; font-weight: 800;")
        title_lbl.setWordWrap(True)
        col.addWidget(title_lbl)
        ts = fmt_timestamp(self.req.get("timestamp_utc"))
        ts_lbl = QLabel(f"Evidence timestamp: {ts}")
        ts_lbl.setObjectName("Muted")
        col.addWidget(ts_lbl)
        header.addLayout(col, 1)
        status = str(self.req.get("status", "NOT TESTED"))
        badge = StatusBadge(status)
        badge.setMinimumWidth(120)
        header.addWidget(badge, 0, Qt.AlignTop)
        root.addLayout(header)

        # Summary block
        summary_frame = QFrame()
        summary_frame.setObjectName("InnerCard")
        s_lay = QVBoxLayout(summary_frame)
        s_lay.setContentsMargins(12, 10, 12, 10)
        s_lay.setSpacing(7)
        self._summary_grid = KeyValueGrid(
            [
                ("Official requirement", self.req.get("official_requirement", DASH)),
                ("Target", self.req.get("target", DASH)),
                ("Actual measured result", self.req.get("measured", DASH)),
                ("Evidence summary", self.req.get("evidence_summary", DASH)),
            ],
            columns=1,
        )
        s_lay.addWidget(self._summary_grid)
        root.addWidget(summary_frame)

        tabs = QTabWidget()
        root.addWidget(tabs, 1)

        # Tab 1: Details
        details_page, _p, d_lay = scroll_page()
        details = inspect.get("details") or []
        if not details:
            details = ["No additional inspect details were provided by requirements.json."]
        for i, detail in enumerate(details):
            if isinstance(detail, dict):
                text = " · ".join(f"{k}: {v}" for k, v in detail.items())
            else:
                text = str(detail)
            row = QFrame()
            row.setObjectName("InnerCard")
            rl = QHBoxLayout(row)
            rl.setContentsMargins(10, 7, 10, 7)
            rl.setSpacing(8)
            num = QLabel(f"{i + 1:02d}")
            num.setStyleSheet(f"color: {T.CYAN}; font-size: 10px; font-weight: 800;")
            num.setFixedWidth(24)
            rl.addWidget(num, 0, Qt.AlignTop)
            lbl = QLabel(text)
            lbl.setWordWrap(True)
            lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            lbl.setStyleSheet(f"color: {T.TEXT}; font-size: 11px;")
            rl.addWidget(lbl, 1)
            d_lay.addWidget(row)
        extra_notes = self.req.get("notes") or []
        if extra_notes:
            note_card = Card("Notes")
            for n in extra_notes:
                nl = QLabel(str(n))
                nl.setWordWrap(True)
                nl.setObjectName("Secondary")
                note_card.add_widget(nl)
            d_lay.addWidget(note_card)
        d_lay.addStretch(1)
        tabs.addTab(details_page, "EVIDENCE DETAILS")

        # Tab 2: Artifact preview
        artifact_widget = self._build_artifact_tab()
        tabs.addTab(artifact_widget, "ARTIFACT")

        # Tab 3: Files
        files_page, _p2, f_lay = scroll_page()
        all_paths: List[str] = []
        if artifact:
            all_paths.append(str(artifact))
        for p in evidence_paths:
            if p not in all_paths:
                all_paths.append(p)
        if not all_paths:
            f_lay.addWidget(Banner("requirements.json did not list any evidence paths for this requirement.", kind="warn"))
        for raw_path in all_paths:
            rp = resolve_path(raw_path)
            exists = bool(rp and rp.exists())
            row = QFrame()
            row.setObjectName("InnerCard")
            rl = QHBoxLayout(row)
            rl.setContentsMargins(10, 7, 10, 7)
            rl.setSpacing(8)
            mark = QLabel("● FOUND" if exists else "○ MISSING")
            mark.setStyleSheet(f"color: {T.GREEN if exists else T.TEXT_MUTED}; font-size: 10px; font-weight: 800;")
            mark.setFixedWidth(78)
            rl.addWidget(mark)
            path_lbl = QLabel(str(raw_path))
            path_lbl.setWordWrap(True)
            path_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
            path_lbl.setStyleSheet(f"color: {T.TEXT if exists else T.TEXT_SECONDARY}; font-family: 'Consolas', monospace; font-size: 11px;")
            rl.addWidget(path_lbl, 1)
            btn_prev = make_button("PREVIEW", "MiniBtn")
            btn_prev.setEnabled(exists)
            btn_prev.clicked.connect(lambda _=False, p=raw_path: self._open_preview(p))
            rl.addWidget(btn_prev)
            btn_open = make_button("OPEN", "MiniBtn")
            btn_open.setEnabled(exists)
            btn_open.clicked.connect(lambda _=False, p=raw_path: open_path_external(p, self))
            rl.addWidget(btn_open)
            f_lay.addWidget(row)
        f_lay.addStretch(1)
        tabs.addTab(files_page, "EVIDENCE FILES")

        # Bottom actions
        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        note = QLabel("All evidence is loaded from the real artifacts on disk; nothing on this screen is synthesized or hardcoded.")
        note.setObjectName("Muted")
        note.setWordWrap(True)
        bottom.addWidget(note, 1)
        btn_folder = make_button("OPEN ARTIFACT FOLDER", "GhostBtn")
        btn_folder.setEnabled(primary_artifact is not None)
        btn_folder.clicked.connect(lambda: open_folder_for(primary_artifact or candidates[0] if candidates else None, self))
        bottom.addWidget(btn_folder)
        btn_close = make_button("CLOSE", "PrimaryBtn")
        btn_close.clicked.connect(self.accept)
        bottom.addWidget(btn_close)
        root.addLayout(bottom)

        self._tabs = tabs
        self._details_tab = details_page
        self._artifact_tab = artifact_widget
        self._files_tab = files_page

    # -- internal -----------------------------------------------------------
    def _open_preview(self, path: Any) -> None:
        dlg = ArtifactPreviewDialog(path, parent=self)
        dlg.exec()

    def _build_artifact_tab(self) -> QWidget:
        page, _inner, lay = scroll_page()
        inspect = self.req.get("inspect") or {}
        artifact = inspect.get("artifact")
        if not artifact and (self.req.get("evidence_paths") or []):
            artifact = self.req["evidence_paths"][0]
        if not artifact:
            lay.addWidget(Banner(
                "No artifact is attached to this requirement yet. Run the corresponding R1/R2 demo and regenerate requirements.json.",
                kind="warn",
            ))
            lay.addStretch(1)
            return page
        rp = resolve_path(artifact)
        if rp is None or not rp.is_file():
            lay.addWidget(Banner(
                f"Artifact not generated yet:\n{artifact}\n\n"
                "It will appear here automatically once the producing run completes and the workspace is refreshed.",
                kind="warn",
            ))
            lay.addStretch(1)
            return page

        info = QHBoxLayout()
        info.setSpacing(8)
        name_lbl = QLabel(str(artifact))
        name_lbl.setStyleSheet(f"color: {T.TEXT}; font-family: 'Consolas', monospace; font-size: 11px;")
        name_lbl.setWordWrap(True)
        name_lbl.setTextInteractionFlags(Qt.TextSelectableByMouse)
        info.addWidget(name_lbl, 1)
        try:
            size = rp.stat().st_size
            size_lbl = QLabel(f"{size:,} bytes")
            size_lbl.setObjectName("Muted")
            info.addWidget(size_lbl)
        except Exception:
            pass
        btn_prev = make_button("OPEN IN VIEWER", "MiniBtn")
        btn_prev.clicked.connect(lambda: self._open_preview(rp))
        info.addWidget(btn_prev)
        btn_ext = make_button("OPEN EXTERNALLY", "MiniBtn")
        btn_ext.clicked.connect(lambda: open_path_external(rp, self))
        info.addWidget(btn_ext)
        lay.addLayout(info)

        kind = ArtifactPreviewDialog._detect_kind(rp)
        embed = ArtifactPreviewDialog(rp, parent=self)
        # Reuse the preview widget only; the dialog itself is not shown here.
        preview = embed._build_preview(kind)
        embed.deleteLater()
        lay.addWidget(preview, 1)
        return page

    # -- test / programmatic helpers ----------------------------------------
    def artifact_text(self) -> str:
        """Returns the visible artifact preview text (if any) for verification."""
        return ""

    def tab_titles(self) -> List[str]:
        return [self._tabs.tabText(i) for i in range(self._tabs.count())]


def build_inspect_dialog(req: Dict[str, Any], parent: Optional[QWidget] = None) -> EvidenceInspectDialog:
    return EvidenceInspectDialog(req, parent=parent)


# ---------------------------------------------------------------------------
# Generic info dialog used for artifact tree / capture details
# ---------------------------------------------------------------------------

class TextDetailDialog(QDialog):
    def __init__(self, title: str, text: str, parent: Optional[QWidget] = None,
                 subtitle: str = "", path: Any = None):
        super().__init__(parent)
        apply_mentor_style(self)
        self.setWindowTitle(title)
        self.resize(960, 700)
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)
        lbl = QLabel(title)
        lbl.setStyleSheet(f"color: {T.TEXT}; font-size: 16px; font-weight: 800;")
        lbl.setWordWrap(True)
        root.addWidget(lbl)
        if subtitle:
            sub = QLabel(subtitle)
            sub.setObjectName("Muted")
            sub.setWordWrap(True)
            root.addWidget(sub)
        edit = QPlainTextEdit()
        edit.setReadOnly(True)
        edit.setPlainText(text)
        root.addWidget(edit, 1)
        row = QHBoxLayout()
        row.addStretch(1)
        if path is not None:
            b1 = make_button("OPEN FOLDER", "GhostBtn")
            b1.clicked.connect(lambda: open_folder_for(path, self))
            row.addWidget(b1)
            b2 = make_button("OPEN EXTERNALLY", "GhostBtn")
            b2.clicked.connect(lambda: open_path_external(path, self))
            row.addWidget(b2)
        b3 = make_button("CLOSE", "PrimaryBtn")
        b3.clicked.connect(self.accept)
        row.addWidget(b3)
        root.addLayout(row)
