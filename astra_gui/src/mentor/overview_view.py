"""Requirement Overview tab: the eight official checks at a glance."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from . import tokens as T
from .common import (
    Banner,
    Card,
    EvidenceInspectDialog,
    StatTile,
    StatusBadge,
    fmt_timestamp,
    make_button,
    scroll_page,
)


class RequirementCard(QFrame):
    """Full-width card for one official requirement."""

    inspect_clicked = Signal(str)
    tab_clicked = Signal(str)

    def __init__(self, req: Dict[str, Any], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.req = req
        self.setObjectName("MentorCard")
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        rid = str(req.get("id", "REQ"))
        view = str(req.get("view") or ("r1" if rid.startswith("R1") else "r2"))
        status = str(req.get("status", "NOT TESTED"))

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 12, 16, 12)
        root.setSpacing(8)

        # Header row: id chip, title, status badge
        top = QHBoxLayout()
        top.setSpacing(10)
        self.id_label = QLabel(rid)
        self.id_label.setStyleSheet(
            f"QLabel {{ color: {T.CYAN}; background-color: {T.CYAN}14; border: 1px solid {T.CYAN}66; "
            f"border-radius: 9px; padding: 2px 10px; font-weight: 800; font-size: 11px; letter-spacing: 0.5px; }}"
        )
        self.id_label.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        top.addWidget(self.id_label, 0, Qt.AlignVCenter)
        self.title_label = QLabel(str(req.get("title", "")))
        self.title_label.setStyleSheet(f"color: {T.TEXT}; font-size: 14px; font-weight: 800;")
        self.title_label.setWordWrap(True)
        top.addWidget(self.title_label, 1, Qt.AlignVCenter)
        self.status_badge = StatusBadge(status)
        self.status_badge.setMinimumWidth(118)
        top.addWidget(self.status_badge, 0, Qt.AlignVCenter)
        root.addLayout(top)

        # Fact grid: official requirement / target / actual / evidence
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(16)
        grid.setVerticalSpacing(7)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)

        def add_fact(row: int, col: int, label: str, value: Any, value_color: str = T.TEXT):
            cell = QVBoxLayout()
            cell.setContentsMargins(0, 0, 0, 0)
            cell.setSpacing(2)
            lbl = QLabel(label.upper())
            lbl.setStyleSheet(f"color: {T.TEXT_MUTED}; font-size: 9px; font-weight: 800; letter-spacing: 1px;")
            cell.addWidget(lbl)
            val = QLabel("—" if value in (None, "") else str(value))
            val.setWordWrap(True)
            val.setTextInteractionFlags(Qt.TextSelectableByMouse)
            val.setStyleSheet(f"color: {value_color}; font-size: 11px;")
            val.setProperty("fact_label", label)
            cell.addWidget(val)
            grid.addLayout(cell, row, col)

        add_fact(0, 0, "Official requirement", req.get("official_requirement", "—"))
        add_fact(0, 1, "Target", req.get("target", "—"), T.TEXT_SECONDARY)
        add_fact(1, 0, "Actual measured result", req.get("measured", "—"), T.TEXT)
        add_fact(1, 1, "Evidence summary", req.get("evidence_summary", "—"), T.TEXT_SECONDARY)
        root.addLayout(grid)

        # Footer: timestamp + buttons
        bottom = QHBoxLayout()
        bottom.setSpacing(8)
        ts = fmt_timestamp(req.get("timestamp_utc"))
        ts_lbl = QLabel(f"Measured / updated: {ts}")
        ts_lbl.setObjectName("Muted")
        bottom.addWidget(ts_lbl, 1)
        paths = req.get("evidence_paths") or []
        if paths:
            path_lbl = QLabel(f"{len(paths)} evidence path(s)")
            path_lbl.setObjectName("Muted")
            bottom.addWidget(path_lbl)
        self.btn_tab = make_button("OPEN R1 TAB" if view == "r1" else "OPEN R2 TAB", "GhostBtn")
        self.btn_tab.setToolTip("Jump to the detailed evidence view for this requirement")
        self.btn_tab.clicked.connect(lambda: self.tab_clicked.emit(view))
        bottom.addWidget(self.btn_tab)
        self.inspect_button = make_button("INSPECT / VIEW EVIDENCE", "PrimaryBtn")
        self.inspect_button.setToolTip("Open the actual supporting artifact and measured details")
        self.inspect_button.clicked.connect(lambda: self.inspect_clicked.emit(rid))
        bottom.addWidget(self.inspect_button)
        root.addLayout(bottom)


class OverviewView(QWidget):
    """Requirement Overview with summary counts and the exact eight checks."""

    refresh_requested = Signal()
    tab_requested = Signal(str)  # "r1" | "r2" | "evidence"

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setObjectName("MentorPage")
        self._book: Dict[str, Any] = {}
        self._r1: Dict[str, Any] = {}
        self._r2: Dict[str, Any] = {}
        self.cards: Dict[str, RequirementCard] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.scroll, self.page, self.layout = scroll_page()
        outer.addWidget(self.scroll)

        # Intro banner
        intro = Card("PHASE 2 — MENTOR DEMONSTRATION", "Official requirement checklist · eight checks · evidence-linked")
        self.source_banner = Banner("Loading requirements…", kind="info")
        self.source_banner.add_button("REFRESH EVIDENCE", "MiniBtn").clicked.connect(self.refresh_requested.emit)
        intro.add_widget(self.source_banner)
        self.layout.addWidget(intro)

        # Summary tiles
        self.summary_strip = QFrame()
        self.summary_strip.setObjectName("InnerCard")
        strip_lay = QHBoxLayout(self.summary_strip)
        strip_lay.setContentsMargins(12, 10, 12, 10)
        strip_lay.setSpacing(10)
        self.summary_tiles: Dict[str, StatTile] = {}
        tile_defs = [
            ("VERIFIED", T.GREEN),
            ("PARTIAL", T.AMBER),
            ("FAILED", T.RED),
            ("NOT TESTED", T.TEXT_MUTED),
            ("RUNNING", T.CYAN),
        ]
        self.total_tile = StatTile("TOTAL CHECKS", "8", "exact official list", accent=T.TEXT)
        strip_lay.addWidget(self.total_tile)
        for key, color in tile_defs:
            tile = StatTile(key, "0", "checks", accent=color)
            self.summary_tiles[key] = tile
            strip_lay.addWidget(tile)
        self.layout.addWidget(self.summary_strip)

        self.cards_container = QWidget()
        self.cards_layout = QVBoxLayout(self.cards_container)
        self.cards_layout.setContentsMargins(0, 0, 0, 0)
        self.cards_layout.setSpacing(12)
        self.layout.addWidget(self.cards_container)
        self.layout.addStretch(1)

    # -- data ---------------------------------------------------------------
    def set_data(self, book: Dict[str, Any], r1: Optional[Dict[str, Any]] = None,
                 r2: Optional[Dict[str, Any]] = None) -> None:
        self._book = book or {}
        self._r1 = r1 or {}
        self._r2 = r2 or {}
        requirements = self._book.get("requirements") or []

        # Source banner
        source = self._book.get("source")
        req_path = self._book.get("artifact_dir", "")
        generated = fmt_timestamp(self._book.get("generated_utc"))
        if source == "requirements.json":
            self.source_banner.set_kind("ok")
            self.source_banner.set_text(
                f"Authoritative status source: outputs/mentor_demo/requirements.json · generated {generated} · "
                f"all eight checks below are rendered directly from this file; the Inspect buttons open the real artifacts on disk."
            )
        else:
            self.source_banner.set_kind("warn")
            self.source_banner.set_text(
                "requirements.json has not been generated yet — showing honest NOT TESTED placeholders for all eight checks. "
                "No status is hardcoded or fabricated; raw R1/R2 artifacts are loaded in their tabs, and INSPECT still opens any real evidence available."
            )

        # Summary tiles
        summary = self._book.get("summary") or {}
        total = int(summary.get("total", len(requirements)) or len(requirements))
        self.total_tile.set_value(str(total), "exact official list")
        self.summary_tiles["VERIFIED"].set_value(str(summary.get("verified", 0)), "targets met with evidence")
        self.summary_tiles["PARTIAL"].set_value(str(summary.get("partial", 0)), "partially met / honest caveat")
        self.summary_tiles["FAILED"].set_value(str(summary.get("failed", 0)), "measured below target")
        self.summary_tiles["NOT TESTED"].set_value(str(summary.get("not_tested", 0)), "no verified measurement yet")
        self.summary_tiles["RUNNING"].set_value(str(summary.get("running", 0)), "measurement in progress")

        # Rebuild requirement cards (exactly eight, in official order)
        while self.cards_layout.count():
            item = self.cards_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self.cards = {}
        for req in requirements:
            card = RequirementCard(req)
            card.inspect_clicked.connect(self.open_inspect)
            card.tab_clicked.connect(self.tab_requested.emit)
            self.cards[req["id"]] = card
            self.cards_layout.addWidget(card)

    # -- actions ------------------------------------------------------------
    def open_inspect(self, req_id: str) -> None:
        req = (self._book.get("by_id") or {}).get(req_id)
        if req is None:
            for r in self._book.get("requirements") or []:
                if r.get("id") == req_id:
                    req = r
                    break
        if req is None:
            return
        dialog = EvidenceInspectDialog(req, parent=self)
        dialog.exec()

    def make_inspect_dialog(self, req_id: str) -> Optional[EvidenceInspectDialog]:
        req = (self._book.get("by_id") or {}).get(req_id)
        if req is None:
            return None
        return EvidenceInspectDialog(req, parent=self)
