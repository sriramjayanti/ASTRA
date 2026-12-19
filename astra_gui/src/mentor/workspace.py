"""PHASE 2 — MENTOR DEMONSTRATION workspace.

A full-size window with four tabs:
  * Requirement Overview (exact 8 checks from requirements.json + summary counts)
  * R1 — Live Signal Triage
  * R2 — Blind Recovery Benchmark
  * Technical Evidence

Opened from the main workstation top bar ("PHASE 2 — MENTOR DEMO") or directly
with `python -m astra_gui.main --mentor` / ASTRA_MENTOR_DEMO=1.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from . import tokens as T
from .common import apply_mentor_style, fmt_timestamp, open_folder_for
from .evidence_view import EvidenceView
from .fonts import ensure_app_fonts
from .loaders import (
    ARTIFACT_DIR,
    REPO_ROOT,
    discover_extras,
    load_r1,
    load_r2,
    load_requirements,
)
from .overview_view import OverviewView
from .r1_view import R1View
from .r2_view import R2View

TAB_OVERVIEW = 0
TAB_R1 = 1
TAB_R2 = 2
TAB_EVIDENCE = 3


class MentorWorkspaceWindow(QMainWindow):
    """PHASE 2 — MENTOR DEMONSTRATION full-size workspace."""

    def __init__(self, parent: Optional[QWidget] = None, standalone: bool = False):
        super().__init__(parent)
        ensure_app_fonts()
        self._standalone = bool(standalone)
        self._workstation: Optional[QWidget] = parent if parent is not None else None
        self._closing = False
        self.book: Dict[str, Any] = {}
        self.r1: Dict[str, Any] = {}
        self.r2: Dict[str, Any] = {}
        self.extras: Dict[str, Any] = {}

        self.setWindowTitle("ASTRA — PHASE 2 — MENTOR DEMONSTRATION")
        self.setObjectName("MentorRoot")
        if not self._standalone and parent is not None:
            self.setWindowFlag(Qt.Window, True)
        apply_mentor_style(self)
        self._fit_to_screen()
        self._build_ui()
        self._wire_signals()
        self.refresh_data(initial=True)

    # ------------------------------------------------------------------ UI
    def _fit_to_screen(self) -> None:
        self.setMinimumSize(1180, 720)
        screen = QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            target_w = min(1780, int(avail.width() * 0.96))
            target_h = min(1060, int(avail.height() * 0.94))
            target_w = max(target_w, 1180)
            target_h = max(target_h, 720)
            self.resize(target_w, target_h)
            self.move(avail.x() + max(0, (avail.width() - target_w) // 2), avail.y() + max(0, (avail.height() - target_h) // 2))
        else:
            self.resize(1600, 1000)

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("MentorRoot")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---- Header ----
        header = QFrame()
        header.setObjectName("MentorHeader")
        header.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        hl = QHBoxLayout(header)
        hl.setContentsMargins(18, 10, 16, 10)
        hl.setSpacing(12)

        phase = QLabel("PHASE 2")
        phase.setStyleSheet(
            f"QLabel {{ color: #04130d; background-color: {T.GREEN}; border-radius: 4px; padding: 4px 10px; "
            f"font-weight: 900; font-size: 11px; letter-spacing: 1px; }}"
        )
        phase.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        hl.addWidget(phase, 0, Qt.AlignVCenter)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        title_row = QHBoxLayout()
        title_row.setSpacing(8)
        self.title_label = QLabel("MENTOR DEMONSTRATION")
        self.title_label.setObjectName("MentorTitle")
        title_row.addWidget(self.title_label)
        self.connect_label = QLabel("MENTOR CONNECT 02")
        self.connect_label.setStyleSheet(
            f"QLabel {{ color: {T.CYAN}; border: 1px solid {T.CYAN}66; border-radius: 8px; padding: 1px 8px; "
            f"font-size: 9px; font-weight: 800; letter-spacing: 1px; }}"
        )
        title_row.addWidget(self.connect_label)
        title_row.addStretch(1)
        title_col.addLayout(title_row)
        self.subtitle_label = QLabel("LIVE SIGNAL TRIAGE  ·  BLIND RECOVERY BENCHMARK  ·  VERIFIABLE EVIDENCE  ·  NO FABRICATED RESULTS")
        self.subtitle_label.setObjectName("MentorSubtitle")
        title_col.addWidget(self.subtitle_label)
        hl.addLayout(title_col, 1)

        self.btn_refresh = QPushButton("REFRESH EVIDENCE")
        self.btn_refresh.setObjectName("GhostBtn")
        self.btn_refresh.setToolTip("Re-read requirements.json, r1_measurements.json and r2_benchmark_official.json from disk")
        self.btn_refresh.setCursor(Qt.PointingHandCursor)
        hl.addWidget(self.btn_refresh, 0, Qt.AlignVCenter)

        self.btn_workstation = QPushButton("OPEN WORKSTATION")
        self.btn_workstation.setObjectName("GhostBtn")
        self.btn_workstation.setToolTip("Bring up the main ASTRA workstation (lazily created when launched with --mentor)")
        self.btn_workstation.setCursor(Qt.PointingHandCursor)
        hl.addWidget(self.btn_workstation, 0, Qt.AlignVCenter)

        self.btn_close = QPushButton("CLOSE WORKSPACE")
        self.btn_close.setObjectName("DangerBtn")
        self.btn_close.setToolTip("Close the Mentor workspace; the workstation remains open if it was launched from there")
        self.btn_close.setCursor(Qt.PointingHandCursor)
        hl.addWidget(self.btn_close, 0, Qt.AlignVCenter)
        root.addWidget(header)

        # ---- Tabs ----
        body = QWidget()
        bl = QVBoxLayout(body)
        bl.setContentsMargins(10, 8, 10, 4)
        bl.setSpacing(6)
        self.tabs = QTabWidget()
        self.tabs.setDocumentMode(False)
        self.tabs.setMovable(False)
        self.overview_view = OverviewView()
        self.r1_view = R1View()
        self.r2_view = R2View()
        self.evidence_view = EvidenceView()
        self.tabs.addTab(self.overview_view, "REQUIREMENT OVERVIEW")
        self.tabs.addTab(self.r1_view, "R1 — LIVE SIGNAL TRIAGE")
        self.tabs.addTab(self.r2_view, "R2 — BLIND RECOVERY BENCHMARK")
        self.tabs.addTab(self.evidence_view, "TECHNICAL EVIDENCE")
        bl.addWidget(self.tabs, 1)
        root.addWidget(body, 1)

        # ---- Footer ----
        footer = QFrame()
        footer.setStyleSheet(f"QFrame {{ background-color: #0b1119; border-top: 1px solid {T.BORDER}; }}")
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(14, 5, 14, 5)
        fl.setSpacing(10)
        self.footer_status = QLabel("Loading evidence…")
        self.footer_status.setObjectName("Muted")
        self.footer_status.setWordWrap(True)
        fl.addWidget(self.footer_status, 1)
        foot_note = QLabel("Evidence source: outputs/mentor_demo on disk · statuses from requirements.json")
        foot_note.setObjectName("Muted")
        fl.addWidget(foot_note, 0)
        root.addWidget(footer)

    def _wire_signals(self) -> None:
        self.btn_refresh.clicked.connect(lambda: self.refresh_data())
        self.btn_workstation.clicked.connect(self.open_workstation)
        self.btn_close.clicked.connect(self.close)
        self.overview_view.refresh_requested.connect(lambda: self.refresh_data())
        self.overview_view.tab_requested.connect(self.switch_tab)
        self.r1_view.refresh_requested.connect(lambda: self.refresh_data())
        self.r2_view.refresh_requested.connect(lambda: self.refresh_data())
        self.r2_view.data_changed.connect(self._on_r2_data_changed)
        self.evidence_view.refresh_requested.connect(lambda: self.refresh_data())

    # ---------------------------------------------------------------- data
    def refresh_data(self, initial: bool = False) -> None:
        """Re-reads all artifacts from disk and updates every tab (no heavy imports)."""
        errors = []
        try:
            r1 = load_r1()
        except Exception as exc:
            r1 = {"present": False, "error": str(exc), "real_sources": [], "latency": {}}
            errors.append(f"R1: {exc}")
        try:
            r2 = load_r2()
        except Exception as exc:
            r2 = {"present": False, "error": str(exc), "captures": []}
            errors.append(f"R2: {exc}")
        try:
            book = load_requirements(r1=r1, r2=r2)
        except Exception as exc:
            book = {"source": "fallback", "requirements": [], "by_id": {}, "summary": {"total": 0}, "error": str(exc)}
            errors.append(f"requirements: {exc}")
        try:
            extras = discover_extras()
        except Exception:
            extras = {}
        self.r1, self.r2, self.book, self.extras = r1, r2, book, extras

        self.overview_view.set_data(book, r1, r2)
        self.r1_view.set_data(book, r1)
        try:
            self.r2_view.set_data(book, r2, r1)
        except Exception as exc:  # keep the rest of the workspace usable even if R2 rendering fails
            errors.append(f"R2 view: {exc}")
        self.evidence_view.set_data(book, r1, r2, extras)

        now = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
        req_source = "requirements.json" if book.get("source") == "requirements.json" else "fallback (NOT TESTED placeholders)"
        r1_txt = f"R1 artifact loaded ({len(r1.get('real_sources', []))} real source(s))" if r1.get("present") else "R1 artifact missing"
        r2_txt = f"R2 artifact loaded ({r2.get('mode') or 'mode ?'} · {len(r2.get('captures', []))} capture rows)" if r2.get("present") else "R2 artifact missing"
        self.footer_status.setText(
            f"Evidence refreshed {now} · status source: {req_source} · {r1_txt} · {r2_txt}"
            + (f" · WARNINGS: {'; '.join(errors)}" if errors else "")
        )
        if not initial:
            self._flash_status(f"Evidence refreshed at {now}")
        else:
            self._flash_status("Workspace ready · evidence loaded from outputs/mentor_demo")

    def _flash_status(self, text: str) -> None:
        # Footer already shows the refresh summary; update the window title tooltip/status.
        self.setWindowTitle(f"ASTRA — PHASE 2 — MENTOR DEMONSTRATION — {text}")

    def _on_r2_data_changed(self) -> None:
        """A background R2 run finished and reloaded the R2 view; refresh all other tabs."""
        try:
            self.refresh_data()
        except Exception:
            pass

    def switch_tab(self, key: Any) -> None:
        mapping = {"overview": TAB_OVERVIEW, "r1": TAB_R1, "r2": TAB_R2, "evidence": TAB_EVIDENCE}
        idx = mapping.get(str(key).lower())
        if idx is not None:
            self.tabs.setCurrentIndex(idx)

    # ------------------------------------------------------------ actions
    def open_workstation(self) -> None:
        """Brings up the main ASTRA workstation; lazily created when launched with --mentor."""
        if self._workstation is None:
            try:
                from ..app.main_window import ASTRAMainWindow

                ws = ASTRAMainWindow()
                ws._mentor_workspace = self  # top-bar button reopens this same workspace instance
                self._workstation = ws
                ws.show()
                ws.raise_()
                ws.activateWindow()
                self.hide()
                return
            except Exception as exc:
                from PySide6.QtWidgets import QMessageBox

                QMessageBox.warning(
                    self,
                    "Workstation unavailable",
                    f"Could not open the main ASTRA workstation:\n{exc}\n\n"
                    "The Mentor workspace remains fully usable; use REFRESH EVIDENCE / the tabs.",
                )
                return
        try:
            self._workstation.showNormal()
            self._workstation.show()
            self._workstation.raise_()
            self._workstation.activateWindow()
            if self._workstation is not self.parent():
                self.hide()
        except Exception:
            pass

    def closeEvent(self, event) -> None:  # noqa: N802
        if self._closing:
            event.accept()
            return
        self._closing = True
        # Stop any background workers before the window is hidden/destroyed.
        for view in (getattr(self, "r1_view", None), getattr(self, "r2_view", None)):
            try:
                if view is not None and hasattr(view, "shutdown"):
                    view.shutdown()
            except Exception:
                pass
        self._closing = False
        event.accept()

    def shutdown(self) -> None:
        """Explicit teardown used by tests / application shutdown."""
        for view in (getattr(self, "r1_view", None), getattr(self, "r2_view", None)):
            try:
                if view is not None and hasattr(view, "shutdown"):
                    view.shutdown()
            except Exception:
                pass
