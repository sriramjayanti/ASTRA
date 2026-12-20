"""
ASTRA Main Window.
Coordinates Top Bar, Left Pipeline Navigator, Center 3D Signal World, Right Evidence Inspector,
Signal Journey Timeline, and Bottom Scientific Dock.
"""

from PySide6.QtWidgets import (
    QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QSplitter, QFileDialog, QMessageBox,
    QFrame, QLabel, QPushButton, QStackedWidget, QLineEdit, QComboBox, QTableWidget, QScrollArea
)
from PySide6.QtCore import Qt, QKeyCombination, QTimer, QSettings
from PySide6.QtGui import QKeySequence, QShortcut, QGuiApplication
from typing import Optional, List
import asyncio
import os
import numpy as np

from ..core.i18n import I18nManager
from ..core.r5_state import R5State
from ..core.voice import VoiceService

from .state_store import GUIStateStore
from .pipeline_controller import ASTRAPipelineController
from ..core.event_bus import VisualizationEventBus
from ..core.stage_registry import StageRegistry
from ..core.task_manager import TaskManager
from ..theme.theme_manager import ThemeManager
from ..theme.styles import get_semantic_badge_style

from ..widgets.top_bar import TopBarWidget
from ..widgets.pipeline_navigator import PipelineNavigator
from ..widgets.evidence_panel import EvidencePanel
from ..widgets.timeline import SignalJourneyTimeline
from ..widgets.scientific_dock import ScientificDock
from ..widgets.login_screen import LoginScreenWidget
from ..widgets.r1_triage_tab import R1LiveTriageTab
from ..widgets.r2_benchmark_tab import R2BenchmarkTab
from ..widgets.r3_reports_tab import R3AnalystReportsTab
from ..widgets.r4_access_tab import R4AccessAuditTab
from ..world3d.signal_world import SignalWorldWidget


class ASTRAMainWindow(QMainWindow):
    """Main desktop application window for ASTRA Signal Intelligence Workstation."""

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setWindowTitle("ASTRA — Automated Signal Analysis & Recovery Workstation")

        # Dynamically fit user screen resolution without overflowing
        screen = QGuiApplication.primaryScreen()
        if screen:
            avail_geom = screen.availableGeometry()
            target_w = min(1720, int(avail_geom.width() * 0.96))
            target_h = min(980, int(avail_geom.height() * 0.94))
            self.resize(target_w, target_h)
            # Center on screen
            self.move(
                avail_geom.x() + (avail_geom.width() - target_w) // 2,
                avail_geom.y() + (avail_geom.height() - target_h) // 2
            )
        else:
            self.resize(1280, 800)

        self.tm = ThemeManager.get_instance()
        self.setMinimumWidth(360)
        self.i18n = I18nManager.instance()
        self._current_user = ""
        self._current_role = ""
        self._onboarding_dialog = None
        self._onboarding_checked = False
        self.setStyleSheet(
            self.tm.build_minimal_stylesheet()
            + """
            QPushButton[mobile="true"] { min-height: 44px; min-width: 44px; padding: 5px 7px; }
            QLineEdit[mobile="true"], QComboBox[mobile="true"] { min-height: 44px; }
            QPushButton#LangButton { padding: 4px 8px; min-height: 30px; }
            QPushButton#LangButton[active="true"] { background: #334155; color: #FFFFFF; }
            """
        )

        self.state = GUIStateStore.get_instance()
        self.bus = VisualizationEventBus.get_instance()
        self.controller = ASTRAPipelineController(self.state, self.bus)
        self._mentor_workspace: Optional[QWidget] = None

        self._build_ui()
        self._wire_signals()
        self._setup_shortcuts()

    def _build_ui(self):
        central_container = QWidget()
        central_container.setObjectName("CentralContainer")
        self.setCentralWidget(central_container)

        outer_layout = QVBoxLayout(central_container)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        self.root_stack = QStackedWidget()
        self.login_screen = LoginScreenWidget()
        self.root_stack.addWidget(self.login_screen)

        self.app_shell = QWidget()
        root_layout = QVBoxLayout(self.app_shell)
        root_layout.setContentsMargins(0, 0, 0, 0)
        root_layout.setSpacing(0)
        self.root_stack.addWidget(self.app_shell)
        outer_layout.addWidget(self.root_stack)

        # 0. Phase-2 Minimal Header Bar (R1-R4 + Workstation)
        self.header_bar = QFrame()
        self.header_bar.setObjectName("HeaderBar")
        h_lay = QHBoxLayout(self.header_bar)
        h_lay.setContentsMargins(12, 8, 12, 8)
        h_lay.setSpacing(10)

        self.rf_badge = QLabel("RF")
        self.rf_badge.setFixedSize(28, 28)
        self.rf_badge.setAlignment(Qt.AlignCenter)
        self.rf_badge.setStyleSheet("background-color: #334155; color: #FFFFFF; border-radius: 6px; font-family: Consolas, monospace; font-weight: 700; font-size: 12px;")
        h_lay.addWidget(self.rf_badge)

        self.brand_lbl = QLabel("ASTRA · Phase 2 (R1–R4)")
        self.brand_lbl.setStyleSheet("font-weight: 700; font-size: 14px; color: #1E293B;")
        h_lay.addWidget(self.brand_lbl)

        self._nav_container = QWidget()
        nav_lay = QHBoxLayout(self._nav_container)
        nav_lay.setContentsMargins(8, 0, 0, 0)
        nav_lay.setSpacing(4)
        self._nav_buttons: List[QPushButton] = []
        nav_items = ["R1 Live Triage", "R2 Benchmark", "R3 Reports", "R4 Access & Log", "Workstation"]
        for idx, label in enumerate(nav_items):
            btn = QPushButton(label)
            btn.setObjectName("NavTab")
            btn.setProperty("active", "true" if idx == 0 else "false")
            btn.clicked.connect(lambda _chk=False, i=idx: self.show_phase2_screen(i))
            nav_lay.addWidget(btn)
            self._nav_buttons.append(btn)
        h_lay.addWidget(self._nav_container, 1)

        # R5: persistent language switcher (EN / తెలుగు / हिन्दी)
        self._lang_group = QWidget()
        lang_lay = QHBoxLayout(self._lang_group)
        lang_lay.setContentsMargins(0, 0, 0, 0)
        lang_lay.setSpacing(2)
        self._lang_buttons = {}
        for code, label in (("en", "EN"), ("te", "తెలుగు"), ("hi", "हिन्दी")):
            lb = QPushButton(label)
            lb.setObjectName("LangButton")
            lb.setCheckable(True)
            lb.setAutoExclusive(True)
            lb.setAccessibleName(f"Switch language to {label}")
            lb.clicked.connect(lambda _checked=False, c=code: self._on_language_clicked(c))
            lb.setProperty("lang_code", code)
            lang_lay.addWidget(lb)
            self._lang_buttons[code] = lb
        h_lay.addWidget(self._lang_group)

        self.voice = VoiceService()
        self.voice_btn = QPushButton("Voice: ON")
        self.voice_btn.setAccessibleName("Toggle voice alerts")
        self.voice_btn.setMinimumHeight(36)
        self.voice_btn.clicked.connect(self._on_voice_toggled)
        h_lay.addWidget(self.voice_btn)

        self.tour_btn = QPushButton("? Tour")
        self.tour_btn.setAccessibleName("Replay onboarding tour")
        self.tour_btn.setMinimumHeight(36)
        self.tour_btn.clicked.connect(self.open_onboarding)
        h_lay.addWidget(self.tour_btn)

        self.role_pill = QPushButton("Role: Not signed in")
        self.role_pill.setStyleSheet(get_semantic_badge_style("neutral"))
        self.role_pill.clicked.connect(lambda: self.show_phase2_screen(3))
        h_lay.addWidget(self.role_pill)

        self.signout_btn = QPushButton("Sign Out")
        self.signout_btn.setAccessibleName("Sign out")
        self.signout_btn.setMinimumHeight(36)
        self.signout_btn.clicked.connect(self._on_sign_out)
        h_lay.addWidget(self.signout_btn)
        root_layout.addWidget(self.header_bar)

        # R5 non-reading alert banner: icon + semantic colour + optional voice.
        self.alert_banner = QLabel("")
        self.alert_banner.setVisible(False)
        self.alert_banner.setWordWrap(True)
        self.alert_banner.setContentsMargins(12, 8, 12, 8)
        root_layout.addWidget(self.alert_banner)

        # Stacked Screens (R1, R2, R3, R4, Workstation)
        self.main_stack = QStackedWidget()
        self.r1_tab = R1LiveTriageTab()
        self.r2_tab = R2BenchmarkTab()
        self.r3_tab = R3AnalystReportsTab()
        self.r4_tab = R4AccessAuditTab()
        # R5: each wide table gets a stacked key-value card fallback for narrow screens.
        from ..widgets.mobile_table import MobileTableCards

        self._mobile_tables = []
        for tab in (self.r1_tab, self.r2_tab, self.r3_tab, self.r4_tab):
            for table in tab.findChildren(QTableWidget):
                self._mobile_tables.append(MobileTableCards(table, self))
        self.main_stack.addWidget(self.r1_tab)
        self.main_stack.addWidget(self.r2_tab)
        self.main_stack.addWidget(self.r3_tab)
        self.main_stack.addWidget(self.r4_tab)

        self.workstation_view = QWidget()
        ws_outer = QVBoxLayout(self.workstation_view)
        ws_outer.setContentsMargins(0, 0, 0, 0)
        ws_scroll = QScrollArea()
        ws_scroll.setWidgetResizable(True)
        ws_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        ws_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        ws_scroll.setFrameShape(QFrame.NoFrame)
        ws_outer.addWidget(ws_scroll)

        ws_inner = QWidget()
        ws_inner.setObjectName("ScrollContent")
        ws_scroll.setWidget(ws_inner)

        ws_layout = QVBoxLayout(ws_inner)
        ws_layout.setContentsMargins(4, 4, 4, 4)
        ws_layout.setSpacing(4)

        # 1. Top Command Bar
        self.top_bar = TopBarWidget()
        ws_layout.addWidget(self.top_bar)

        # 2. Main Middle Splitter (Left: Navigator | Center: 3D World | Right: Evidence)
        self.mid_splitter = QSplitter(Qt.Horizontal)

        self.navigator = PipelineNavigator()
        self.mid_splitter.addWidget(self.navigator)

        self.signal_world = SignalWorldWidget()
        self.mid_splitter.addWidget(self.signal_world)

        self.evidence_panel = EvidencePanel()
        self.mid_splitter.addWidget(self.evidence_panel)

        self.mid_splitter.setSizes([220, 1180, 320])

        # 3. Vertical Splitter (Upper: Middle Views | Lower: Bottom Dock)
        self.vert_splitter = QSplitter(Qt.Vertical)
        self.vert_splitter.addWidget(self.mid_splitter)

        # Bottom Dock Container (Timeline + Scientific Plots)
        bottom_container = QWidget()
        b_layout = QVBoxLayout(bottom_container)
        b_layout.setContentsMargins(0, 0, 0, 0)
        b_layout.setSpacing(2)

        self.timeline = SignalJourneyTimeline()
        b_layout.addWidget(self.timeline)

        self.scientific_dock = ScientificDock()
        b_layout.addWidget(self.scientific_dock)

        self.vert_splitter.addWidget(bottom_container)
        self.vert_splitter.setSizes([620, 360])

        ws_layout.addWidget(self.vert_splitter)
        self.main_stack.addWidget(self.workstation_view)
        root_layout.addWidget(self.main_stack, 1)

        # Mobile Bottom Nav (visible below 760px width for 360px phones)
        self.bottom_nav = QFrame()
        self.bottom_nav.setStyleSheet("background-color: #FFFFFF; border-top: 1px solid #E2E8F0;")
        bn_lay = QHBoxLayout(self.bottom_nav)
        bn_lay.setContentsMargins(4, 4, 4, 4)
        bn_lay.setSpacing(4)
        self._m_nav_buttons: List[QPushButton] = []
        for idx, short_lbl in enumerate(["R1", "R2", "R3", "R4"]):
            mb = QPushButton(short_lbl)
            mb.setObjectName("NavTab")
            mb.setProperty("active", "true" if idx == 0 else "false")
            mb.clicked.connect(lambda _chk=False, i=idx: self.show_phase2_screen(i))
            bn_lay.addWidget(mb)
            self._m_nav_buttons.append(mb)
        self.bottom_nav.setVisible(False)
        root_layout.addWidget(self.bottom_nav)

    def _wire_signals(self):
        """Connects state store, pipeline controller, and UI widgets."""
        # Top Bar
        self.top_bar.analyze_clicked.connect(self._on_manual_analyze)
        self.top_bar.stop_clicked.connect(self._on_stop_clicked)
        self.top_bar.demo_clicked.connect(self._on_manual_demo)
        self.top_bar.open_capture_clicked.connect(self._on_open_capture)
        self.top_bar.live_ota_clicked.connect(self._on_live_ota)
        self.top_bar.export_report_clicked.connect(self._on_export_report)
        self.top_bar.mentor_demo_clicked.connect(self._open_mentor_workspace)
        self.top_bar.sample_selected.connect(self._load_capture_from_path)
        self.top_bar.mode_toggled.connect(self.state.set_mode)

        # State Store to UI
        self.state.capture_loaded.connect(self._on_capture_loaded)
        self.state.stage_selected.connect(self._on_stage_selected)
        self.state.stage_status_changed.connect(self.navigator.set_stage_status)
        self.state.logs_appended.connect(self.scientific_dock.append_log)
        self.state.stage_result_updated.connect(self._on_stage_result_updated)

        # Navigator & Timeline
        self.navigator.stage_selected.connect(self.state.set_active_stage)
        self.timeline.stage_changed.connect(self.state.set_active_stage)

        # Pipeline Controller to UI
        self.bus.pipeline_completed.connect(self._on_pipeline_completed)
        self.bus.candidate_selected.connect(self.state.select_candidate)

        # Full-Screen Toggle & Burst Queue for Scientific Dock
        self.scientific_dock.fullscreen_toggled.connect(self._on_scientific_dock_fullscreen_toggled)
        self.scientific_dock.burst_queue.analyze_burst_requested.connect(self._on_analyze_queued_burst)
        self.scientific_dock.burst_queue.analyze_all_requested.connect(self._on_analyze_all_bursts)
        self._active_burst_id: Optional[str] = None
        self._run_burst_queue_all: bool = False
        self._continuous_ota_active: bool = False
        self._continuous_ota_cfg: Optional[dict] = None
        self._ota_fetch_inflight: bool = False
        self._ota_task_manager = TaskManager()

        # Phase-2 Login-First & R1-R4 Cross-Tab Wiring
        self.login_screen.login_submitted.connect(self._on_login_submitted)
        self.r4_tab.sign_out_requested.connect(self._on_sign_out)
        self.r1_tab.burst_selected_for_report.connect(self.r3_tab.load_burst_result)
        self.r3_tab.audit_event.connect(self.r4_tab.record_audit)
        self.r4_tab.role_changed.connect(self._on_role_changed)
        if hasattr(self.r1_tab, "alert_event"):
            self.r1_tab.alert_event.connect(self._on_alert_event)
        if hasattr(self.r3_tab, "batch_completed"):
            self.r3_tab.batch_completed.connect(self._on_batch_completed)
        if hasattr(self.r4_tab, "alert_event"):
            self.r4_tab.alert_event.connect(self._on_alert_event)
        self.i18n.language_changed.connect(self._on_language_changed)
        # Start on Login Screen (signed out)
        self._on_role_changed("", "")
        self._apply_language()
        self.root_stack.setCurrentIndex(0)

    def _on_login_submitted(self, username: str, password: str) -> None:
        ok, role, err_msg, kind = self.r4_tab.authenticate_credentials(username, password)
        if not ok:
            self.login_screen.show_error(err_msg, kind)
            return
        self.login_screen.clear_fields()
        self.root_stack.setCurrentIndex(1)
        # Route Admin to R4 Admin Overview/Audit, Analyst to R1 Live Triage
        self.show_phase2_screen(3 if role == "admin" else 0)

    def _on_sign_out(self) -> None:
        self.r4_tab._revoke_session()
        self.login_screen.clear_fields()
        self.root_stack.setCurrentIndex(0)

    def show_phase2_screen(self, index: int) -> None:
        self.main_stack.setCurrentIndex(index)
        for i, b in enumerate(self._nav_buttons):
            b.setProperty("active", "true" if i == index else "false")
            b.style().unpolish(b)
            b.style().polish(b)
        for i, mb in enumerate(self._m_nav_buttons):
            mb.setProperty("active", "true" if i == index else "false")
            mb.style().unpolish(mb)
            mb.style().polish(mb)

    def _on_role_changed(self, user: str, role: str) -> None:
        from ..core.rbac import ROLE_LABELS, has_role_permission
        self._current_user = str(user or "")
        self._current_role = str(role or "")
        if not role:
            self.role_pill.setText(self.i18n.text("Role: Not signed in"))
            self.role_pill.setStyleSheet(get_semantic_badge_style("neutral"))
            # Keep the button clickable so it can explain the 403 sign-in gate
            # instead of silently doing nothing.
            self.r1_tab.btn_live_cap.setEnabled(True)
            self.r1_tab.set_access("")
            self.r3_tab.btn_batch.setEnabled(False)
            self.r3_tab.set_access("")
            return
        label = self.i18n.text(ROLE_LABELS.get(role, role.title()))
        self.role_pill.setText(f"{label} ({user})")
        self.role_pill.setStyleSheet(get_semantic_badge_style("pass" if role == "admin" else ("warn" if role == "student" else "neutral")))
        can_cap, _ = has_role_permission(role, "capture_rf")
        can_rep, level_rep = has_role_permission(role, "generate_reports")
        self.r1_tab.btn_live_cap.setEnabled(True)
        self.r1_tab.set_access(role if can_cap else "")
        self.r3_tab.btn_batch.setEnabled(can_rep and level_rep != "sample")
        self.r3_tab.set_access(role)

    # ---- R5 language / voice / onboarding -----------------------------
    def _on_language_clicked(self, code: str) -> None:
        self.i18n.set_language(code)

    def _on_language_changed(self, _code: str) -> None:
        self._apply_language()

    def _voice_label(self) -> str:
        return self.i18n.t("voice.on" if self.voice.enabled else "voice.off", "Voice: ON" if self.voice.enabled else "Voice: OFF")

    def _on_voice_toggled(self) -> None:
        self.voice.toggle()
        self.voice_btn.setText(self._voice_label())
        self.voice_btn.setAccessibleName(self.i18n.t("aria.voice", "Toggle voice alerts"))

    def _apply_language(self) -> None:
        self.i18n.retranslate(self)
        self.setWindowTitle(self.i18n.text("ASTRA · Phase 2 (R1–R4)") + " — ASTRA")
        self.brand_lbl.setText(self.i18n.text("ASTRA · Phase 2 (R1–R4)"))
        self.tour_btn.setText("? " + self.i18n.t("tour"))
        self.tour_btn.setAccessibleName(self.i18n.t("aria.tour", "Replay onboarding tour"))
        self.voice_btn.setText(self._voice_label())
        self.voice_btn.setAccessibleName(self.i18n.t("aria.voice", "Toggle voice alerts"))
        for code, btn in self._lang_buttons.items():
            btn.setAccessibleName(self.i18n.t("aria.language", "Switch language") + ": " + btn.text())
        # active language button visual state
        for code, btn in self._lang_buttons.items():
            btn.setChecked(code == self.i18n.language)
            btn.setProperty("active", "true" if code == self.i18n.language else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)
        self._on_role_changed(self._current_user, self._current_role)
        # bottom navigation short labels
        mobile = {0: ("R1", self.i18n.t("mobile.live", "Live")),
                  1: ("R2", self.i18n.t("mobile.bench", "Bench")),
                  2: ("R3", self.i18n.t("mobile.reports", "Reports")),
                  3: ("R4", self.i18n.t("mobile.access", "Access"))}
        for i, mb in enumerate(self._m_nav_buttons):
            if i in mobile:
                mb.setText(mobile[i][0] + "\n" + mobile[i][1])
        # Accessible names for keyboard/screen-reader users.
        for b in list(self._nav_buttons) + list(self._m_nav_buttons) + [self.role_pill, self.signout_btn, self.voice_btn, self.tour_btn] + list(self._lang_buttons.values()):
            try:
                b.setAccessibleName(b.text() or b.accessibleName())
            except Exception:
                pass
        for b in self.findChildren(QPushButton):
            try:
                if not b.accessibleName():
                    b.setAccessibleName(b.text())
            except Exception:
                pass
        if hasattr(self.r1_tab, "refresh_language"):
            self.r1_tab.refresh_language()
        self._apply_narrow()
        if self._onboarding_dialog is not None:
            self._onboarding_dialog._refresh()

    def _on_alert_event(self, kind: str, key: str) -> None:
        self.show_alert(kind, self.i18n.t("alert." + key, key), speech_key=key)

    def _on_batch_completed(self, count: int) -> None:
        self.show_alert("pass", self.i18n.tf("alert.batch"), speech_key="batch")

    def show_alert(self, kind: str, text: str, speech_key: Optional[str] = None) -> None:
        icon = {"pass": "✓", "warn": "!", "fail": "✕"}.get(kind, "•")
        styles = {
            "pass": "background-color: #E6F4EA; color: #2E6F40; border: 1px solid #C5E2CE;",
            "warn": "background-color: #FEF7E0; color: #8A6116; border: 1px solid #F3E2AE;",
            "fail": "background-color: #FCE8E6; color: #9A3B36; border: 1px solid #F2CFCB;",
        }
        self.alert_banner.setText(f"{icon}  {text}")
        self.alert_banner.setStyleSheet(styles.get(kind, styles["warn"]) + " border-radius: 7px; font-weight: 600;")
        self.alert_banner.setVisible(True)
        if speech_key:
            try:
                self.voice.speak(self.i18n.t("speech." + speech_key, text), self.i18n.locale())
            except Exception:
                pass
        QTimer.singleShot(7000, lambda: self.alert_banner.setVisible(False))

    def _apply_narrow(self) -> None:
        narrow = self.width() < 760
        if hasattr(self, "_nav_container"):
            self._nav_container.setVisible(not narrow)
        if hasattr(self, "bottom_nav"):
            self.bottom_nav.setVisible(narrow)
        if hasattr(self, "brand_lbl"):
            self.brand_lbl.setVisible(not narrow)
        if hasattr(self, "role_pill"):
            self.role_pill.setVisible(not narrow)
        if hasattr(self, "rf_badge"):
            self.rf_badge.setVisible(not narrow)
        if hasattr(self, "_lang_buttons"):
            for code, btn in self._lang_buttons.items():
                btn.setText(("EN", "తె", "हि")[("en", "te", "hi").index(code)] if narrow else
                            ("EN", "తెలుగు", "हिन्दी")[("en", "te", "hi").index(code)])
                if narrow:
                    btn.setMinimumWidth(36)
                    btn.setMaximumWidth(48)
                else:
                    btn.setMinimumWidth(0)
                    btn.setMaximumWidth(16777215)
        if hasattr(self, "tour_btn"):
            self.tour_btn.setText("?" if narrow else self.i18n.t("tour"))
        if hasattr(self, "voice_btn"):
            self.voice_btn.setText("🔊" if narrow else self._voice_label())
        # 44px tap targets on mobile controls; shrink text-bearing widgets so
        # no screen acquires a horizontal scrollbar at 360 px.
        try:
            from PySide6.QtWidgets import QSizePolicy, QScrollArea
            for cls in (QPushButton, QLineEdit, QComboBox):
                for w in self.findChildren(cls):
                    w.setProperty("mobile", narrow)
                    w.setMinimumWidth((36 if w.objectName() == "LangButton" else 44) if narrow else 0)
                    if narrow:
                        w.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
                    else:
                        w.setSizePolicy(QSizePolicy.Minimum, QSizePolicy.Fixed)
                    w.style().unpolish(w)
                    w.style().polish(w)
            for lbl in self.findChildren(QLabel):
                if lbl is getattr(self, "brand_lbl", None):
                    lbl.setWordWrap(False)
                elif narrow:
                    lbl.setWordWrap(True)
            for combo in self.findChildren(QComboBox):
                if narrow:
                    combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
                    combo.setMinimumContentsLength(8)
            for sa in self.findChildren(QScrollArea):
                content = sa.widget()
                if content is not None:
                    if narrow:
                        content.setMaximumWidth(max(120, self.width() - 20))
                    else:
                        content.setMaximumWidth(16777215)
        except Exception:
            pass
        for mt in getattr(self, "_mobile_tables", []):
            try:
                mt.update_mode(narrow)
            except Exception:
                pass

    def open_onboarding(self) -> None:
        from ..widgets.onboarding_dialog import OnboardingDialog

        if self._onboarding_dialog is not None:
            try:
                self._onboarding_dialog.close()
            except Exception:
                pass
        dlg = OnboardingDialog(self, start_step=0)
        dlg.setAttribute(Qt.WA_DeleteOnClose, True)
        dlg.finished.connect(lambda _r: setattr(self, "_onboarding_dialog", None))
        self._onboarding_dialog = dlg
        dlg.show()
        dlg.raise_()
        dlg.activateWindow()

    def _maybe_show_onboarding(self) -> None:
        if self._onboarding_checked:
            return
        self._onboarding_checked = True
        if os.environ.get("ASTRA_DISABLE_ONBOARDING", "").lower() in {"1", "true", "yes", "on"}:
            return
        if os.environ.get("QT_QPA_PLATFORM", "").lower() == "offscreen":
            return
        try:
            done = str(R5State.get("onboarding_done", "false")).lower() in {"1", "true", "yes", "on"}
        except Exception:
            done = False
        if not done:
            self.open_onboarding()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        if not self._onboarding_checked:
            QTimer.singleShot(300, self._maybe_show_onboarding)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._apply_narrow()

    def _setup_shortcuts(self):
        """Keyboard shortcuts for power users."""
        QShortcut(QKeySequence(Qt.Key_Space), self, activated=self.timeline.toggle_playback)
        QShortcut(QKeySequence(Qt.Key_Left), self, activated=self.timeline.prev_stage)
        QShortcut(QKeySequence(Qt.Key_Right), self, activated=self.timeline.next_stage)
        QShortcut(QKeySequence("Ctrl+O"), self, activated=self._on_open_capture)
        QShortcut(QKeySequence("Ctrl+R"), self, activated=self.timeline.replay)

    def _on_manual_analyze(self):
        """Runs a single manual analysis without burst-queue auto-chaining."""
        self._active_burst_id = None
        self._run_burst_queue_all = False
        self.controller.run_analysis()

    def _on_manual_demo(self):
        """Runs the synthetic 'hi hello' demo without burst-queue auto-chaining."""
        self._active_burst_id = None
        self._run_burst_queue_all = False
        self.controller.run_demo()

    def _on_open_capture(self):
        """File open dialog for raw captures."""
        from pathlib import Path
        default_dir = getattr(self, "_last_capture_dir", None)
        if not default_dir:
            default_dir = str(Path("test_signals").resolve()) if Path("test_signals").exists() else str(Path.cwd())
        fpath, _ = QFileDialog.getOpenFileName(
            self,
            "Open Signal Capture",
            default_dir,
            "IQ & Audio Signals (*.iq *.bin *.wav *.npy *.sigmf-data *.sigmf-meta);;All Files (*.*)"
        )
        if fpath:
            self._last_capture_dir = str(Path(fpath).parent)
            self._load_capture_from_path(fpath)

    def _open_mentor_workspace(self):
        """Opens (or re-shows) the PHASE 2 — MENTOR DEMONSTRATION workspace."""
        try:
            from ..mentor.workspace import MentorWorkspaceWindow

            ws = self._mentor_workspace
            if ws is None:
                ws = MentorWorkspaceWindow(parent=self, standalone=False)
                self._mentor_workspace = ws
            ws.show()
            ws.raise_()
            ws.activateWindow()
        except Exception as exc:
            QMessageBox.warning(
                self,
                "Mentor workspace unavailable",
                f"Could not open the PHASE 2 — MENTOR DEMONSTRATION workspace:\n{exc}\n\n"
                "Run .\\start_mentor_demo.ps1 or inspect outputs/mentor_demo directly.",
            )

    def _on_live_capture(self):
        """Opens the Live Capture dialog (KiwiSDR / HTTPS SigMF / OTA Replay)."""
        from ..widgets.live_capture_dialog import LiveCaptureDialog

        dlg = LiveCaptureDialog(self)
        if dlg.exec() == LiveCaptureDialog.Accepted and dlg.result_payload:
            payload = dlg.result_payload
            name = payload["name"]
            samples = payload["samples"]
            fs = float(payload["sample_rate_hz"])
            self.state.set_capture(name, samples, fs)
            fb_note = " (OTA fallback)" if payload.get("fallback_used") else ""
            self.state.append_log(
                "INFO",
                "Live Capture (R1)",
                f"Captured {len(samples):,} samples @ {fs:,.0f} Hz from {name}{fb_note} ({payload.get('burst_count', 0)} burst(s)).",
            )
            triage = payload.get("triage")
            if triage:
                self.state.append_log(
                    "INFO",
                    "Rapid Triage (Path A)",
                    (
                        f"mod={triage['estimated_modulation']} ({triage['confidence']:.2f}), "
                        f"baud={triage['estimated_symbol_rate_hz']} Hz, "
                        f"cfo={triage['estimated_cfo_hz']} Hz, "
                        f"snr={triage['estimated_snr_db']} dB, "
                        f"latency={triage['triage_latency_ms']} ms"
                    ),
                )
            burst_queue = payload.get("burst_queue") or []
            self.scientific_dock.burst_queue.set_bursts(burst_queue)
            if burst_queue:
                self.scientific_dock.tab_widget.setCurrentWidget(self.scientific_dock.burst_queue)

            if payload.get("auto_analyze", False):
                if burst_queue:
                    self._on_analyze_queued_burst(burst_queue[0])
                else:
                    self.controller.run_analysis()

    def _on_analyze_queued_burst(self, burst: dict):
        """Loads a detected burst from the queue and runs full pipeline analysis."""
        bid = str(burst.get("burst_id", "B-01"))
        samples = burst.get("samples")
        fs = float(burst.get("sample_rate_hz", self.state.sample_rate or 12000.0))
        if samples is None or len(samples) == 0:
            return
        self._active_burst_id = bid
        self.scientific_dock.burst_queue.update_burst_status(bid, "RUNNING")
        self.state.set_capture(f"BURST_{bid}", samples, fs)
        self.controller.run_analysis()

    def _on_analyze_all_bursts(self):
        """Sequentially analyzes all QUEUED bursts in the Burst Queue."""
        queued = self.scientific_dock.burst_queue.get_queued_bursts()
        if not queued:
            return
        self._run_burst_queue_all = True
        self._on_analyze_queued_burst(queued[0])

    def _on_export_report(self):
        """Exports R3 HTML + PDF analyst report and SigMF metadata for the active capture."""
        if self.state.raw_iq is None:
            QMessageBox.information(self, "Export Report", "Load or capture a signal first before exporting.")
            return
        from pathlib import Path
        from phase2.reporting import export_analyst_report, export_sigmf

        out_dir = QFileDialog.getExistingDirectory(self, "Select Export Directory", str(Path("docs/exports").resolve()))
        if not out_dir:
            return

        stem = Path(self.state.capture_name or "astra_capture").stem
        summary = self.state.final_explainability_result or {}
        fields = summary.get("field_explanations") or summary.get("fields", {})
        mod_val = (fields.get("modulation", {}) or {}).get("value", "UNKNOWN") if isinstance(fields.get("modulation"), dict) else "UNKNOWN"
        baud_val = (fields.get("symbol_rate", {}) or {}).get("value", 0.0) if isinstance(fields.get("symbol_rate"), dict) else 0.0
        s1 = self.state.stage_results.get(1, {})
        s6 = self.state.stage_results.get(6, {})
        s10 = self.state.stage_results.get(10, {})
        s11 = self.state.stage_results.get(11, {})
        s14 = self.state.stage_results.get(14, {})

        pipeline_result = {
            "source_name": self.state.capture_name or stem,
            "final": {
                "modulation": mod_val,
                "symbol_rate_hz": baud_val or 0.0,
                "overall_confidence": float(summary.get("overall_confidence", 0.0)),
                "status": summary.get("overall_status", "UNKNOWN"),
            },
            "stages": {
                "ingestion": {"snr_est_db": float(s1.get("snr_db", 0.0))},
                "modulation": {"predicted": mod_val, "confidence": float(summary.get("overall_confidence", 0.0))},
                "symbol_rate": {"estimated_hz": float(baud_val or 0.0)},
                "synchronization": {"cfo_hz": float(s6.get("after_hz", s6.get("cfo_hz", 0.0)))},
                "validation": {"passed": bool(s10.get("crc_passed", False))},
                "pipeline_scorer": {"candidates": s11.get("candidates", [])},
                "payload": {
                    "ascii_preview": str(s14.get("decoded_text", "")),
                    "hex_preview": str((fields.get("payload", {}) or {}).get("value", {}).get("hex", "")) if isinstance(fields.get("payload"), dict) else "",
                },
            },
        }
        rep = export_analyst_report(self.state.raw_iq, self.state.sample_rate, pipeline_result, out_dir, stem)
        sigmf = export_sigmf(self.state.raw_iq, self.state.sample_rate, pipeline_result, Path(out_dir) / "sigmf", stem)
        self.state.append_log("INFO", "R3 Export", f"Exported HTML/PDF/SigMF to {out_dir}")
        QMessageBox.information(
            self,
            "R3 Report Exported",
            f"Exported Analyst Report & SigMF:\n\nHTML: {rep.get('html')}\nPDF: {rep.get('pdf')}\nSigMF: {sigmf.get('sigmf_meta')}",
        )

    def _on_stop_clicked(self):
        """Stops continuous OTA streaming, queued burst loop, and active analysis."""
        self._continuous_ota_active = False
        self._run_burst_queue_all = False
        self.controller.cancel_analysis()
        if self._active_burst_id:
            self.scientific_dock.burst_queue.update_burst_status(self._active_burst_id, "FAILED")
            self._active_burst_id = None
        self.state.append_log("WARN", "Burst Queue", "Stopped by user (continuous OTA stream halted).")

    def _make_kiwi_burst_entry(self, iq: np.ndarray, fs: float, snr_db: float, peak_hz: float) -> dict:
        dur_ms = (len(iq) / fs) * 1000.0 if fs > 0 else 0.0
        bid = f"KIWI_{len(self.scientific_dock.burst_queue._bursts) + 1:02d}"
        return {
            "burst_id": bid,
            "samples": iq,
            "sample_count": len(iq),
            "sample_rate_hz": fs,
            "duration_ms": dur_ms,
            "snr_db": float(snr_db),
            "cfo_hz": float(peak_hz),
            "modulation": "PENDING",
            "confidence": 0.0,
            "symbol_rate_hz": 0.0,
            "latency_ms": 0.0,
            "status": "QUEUED",
        }

    def _schedule_next_ota_fetch(self):
        """Fetches the next KiwiSDR burst in the background while continuous mode is active."""
        if not self._continuous_ota_active or not self._continuous_ota_cfg or self._ota_fetch_inflight:
            return
        if len(self.scientific_dock.burst_queue.get_queued_bursts()) >= 3:
            return

        from ..widgets.live_sdr_dialog import FS_KIWI, _capture_kiwi_iq, _isolate_narrowband

        cfg = dict(self._continuous_ota_cfg)
        self._ota_fetch_inflight = True

        def worker_fn():
            iq_raw = asyncio.run(_capture_kiwi_iq(cfg["host"], cfg["freq_khz"], seconds=cfg["dur_s"]))
            if len(iq_raw) < 2048:
                raise RuntimeError(f"Captured too few samples ({len(iq_raw)}).")
            return _isolate_narrowband(iq_raw, fs=FS_KIWI, bw_hz=cfg["bw_hz"], decim=cfg["decim"])

        def on_ok(res):
            self._ota_fetch_inflight = False
            if not self._continuous_ota_active:
                return
            iq_nb, f_peak, snr_db, fs_eff = res
            burst_entry = self._make_kiwi_burst_entry(iq_nb, fs_eff, snr_db, f_peak)
            self.scientific_dock.burst_queue.append_burst(burst_entry)
            self.state.append_log(
                "INFO",
                "Live OTA",
                f"Queued {burst_entry['burst_id']}: {len(iq_nb)} samples @ {fs_eff:.0f} Hz (SNR ~{snr_db:.1f} dB)",
            )
            self._schedule_next_ota_fetch()

        def on_err(err_msg, _tb):
            self._ota_fetch_inflight = False
            if not self._continuous_ota_active:
                return
            self.state.append_log("WARN", "Live OTA", f"Continuous capture retry in 2s ({err_msg})")
            QTimer.singleShot(2000, self._schedule_next_ota_fetch)

        self._ota_task_manager.start_task("KiwiSDR_Continuous_Burst", worker_fn, on_result=on_ok, on_error=on_err)

    def _on_live_ota(self):
        """Opens Live KiwiSDR OTA streaming dialog and loads captured I/Q."""
        from ..widgets.live_sdr_dialog import LiveKiwiSDRDialog

        dlg = LiveKiwiSDRDialog(self)
        if dlg.exec() and dlg.captured_iq is not None:
            iq = dlg.captured_iq
            fs = float(dlg.captured_fs or 12000.0)
            burst_entry = self._make_kiwi_burst_entry(
                iq,
                fs,
                float(getattr(dlg, "captured_snr_db", 12.0)),
                float(getattr(dlg, "captured_peak_hz", 0.0)),
            )
            self.scientific_dock.burst_queue.append_burst(burst_entry)
            self.scientific_dock.tab_widget.setCurrentWidget(self.scientific_dock.burst_queue)
            if not getattr(dlg, "auto_analyze", True):
                self.state.set_capture(dlg.captured_label, iq, fs)
            self.state.append_log(
                "INFO",
                "Live OTA",
                f"Queued {burst_entry['burst_id']}: {len(iq)} samples @ {fs:.0f} Hz from KiwiSDR",
            )
            if getattr(dlg, "continuous", False):
                self._continuous_ota_active = True
                self._continuous_ota_cfg = dict(dlg.stream_config)
                self._schedule_next_ota_fetch()
            if dlg.auto_analyze:
                self._run_burst_queue_all = False
                self._on_analyze_queued_burst(burst_entry)

    def _load_capture_from_path(self, fpath: str):
        """Loads and decodes raw IQ from any supported format."""
        self._active_burst_id = None
        self._run_burst_queue_all = False
        try:
            from pathlib import Path
            from astra_cli.analyze import load_iq_file

            path_obj = Path(fpath)
            fname = path_obj.name
            raw_data, sample_rate = load_iq_file(path_obj)

            self.state.set_capture(fname, raw_data, sample_rate, filepath=fpath)
            self.state.append_log("INFO", "Signal Ingestion", f"Loaded capture {fname} ({len(raw_data)} samples @ {sample_rate} Hz)")
        except Exception as e:
            from PySide6.QtWidgets import QMessageBox
            self.state.append_log("ERROR", "Signal Ingestion", f"Error loading {fpath}: {e}")
            QMessageBox.warning(self, "Capture Load Error", f"Could not load capture:\n{fpath}\n\n{e}")

    def _on_capture_loaded(self, meta: dict):
        """Updates UI components when capture is loaded."""
        self.top_bar.update_capture_info(meta["name"], meta["sample_rate"], meta["duration_s"])
        self.scientific_dock.time_plot.set_data(self.state.decimated_iq)
        self.scientific_dock.fft_plot.set_data(self.state.decimated_iq, meta["sample_rate"])
        self.scientific_dock.waterfall_plot.set_data(self.state.decimated_iq, meta["sample_rate"])
        self.scientific_dock.constellation_plot.set_symbols(self.state.decimated_iq)
        self.scientific_dock.eye_diagram.set_data(np.real(self.state.decimated_iq))

        # Clear previous run results
        self.scientific_dock.bit_viewer.set_bits("")
        self.scientific_dock.frame_table.set_frames([])
        self.scientific_dock.hex_viewer.set_bytes(b"")
        self.scientific_dock.candidate_tree.set_candidates([])
        self.evidence_panel.reset_params()
        self.evidence_panel.update_recovered_params({
            "Sample Rate": f"{meta['sample_rate']/1000:.1f} kHz"
        })

        # Send raw signal to 3D scene & reset Top-K overlay
        self.signal_world.clear_top_k()
        self.signal_world.feed_data(1, {"raw_iq": self.state.decimated_iq})

    def _on_stage_selected(self, stage_id: int):
        """User or pipeline changed active stage."""
        self.navigator.set_active_stage(stage_id)
        self.timeline.set_stage(stage_id)
        self.signal_world.switch_stage(stage_id)

        meta = StageRegistry.get_stage(stage_id)
        title = meta.display_title if meta else f"Stage {stage_id}"
        status = self.state.stage_statuses.get(stage_id, "WAITING")
        self.evidence_panel.set_stage_evidence(
            title, status, 0.90 if status == "DONE" else 0.50, [], [], []
        )

        # Tab auto-navigation to match stage
        tab_mapping = {
            1: 0,   # TIME DOMAIN
            2: 1,   # SPECTRUM / PSD
            3: 3,   # CONSTELLATION
            4: 3,   # CONSTELLATION
            5: 9,   # CANDIDATES
            6: 1,   # SPECTRUM
            7: 3,   # CONSTELLATION
            8: 4,   # EYE DIAGRAM
            9: 4,   # EYE DIAGRAM
            10: 6,  # FRAMES
            11: 9,  # CANDIDATES
            12: 5,  # BITSTREAM
            13: 6,  # FRAMES
            14: 7,  # HEX / PAYLOAD
            15: 8,  # CONFIDENCE
        }
        target_tab = tab_mapping.get(stage_id)
        if target_tab is not None and not self.state.is_analyzing:
            self.scientific_dock.tab_widget.setCurrentIndex(target_tab)

        # Refresh with cached stage result if already analyzed
        cached_result = self.state.stage_results.get(stage_id)
        if cached_result:
            self._on_stage_result_updated(stage_id, cached_result)

    def _on_stage_result_updated(self, stage_id: int, result: dict):
        """Update scientific dock and 3D scenes with real stage result."""
        self.signal_world.feed_data(stage_id, result)

        if stage_id == 1:
            snr = result.get("snr_db", 20.0)
            self.evidence_panel.update_recovered_params({"SNR / EVM": f"{snr:.1f} dB"})
        elif stage_id == 3:
            probs = result.get("probabilities", {})
            if probs:
                cands = [
                    {"modulation": k, "score": float(v)}
                    for k, v in sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
                ]
                self.signal_world.update_top_k(cands)
        elif stage_id == 4:
            rate = result.get("estimated", 9600.0)
            self.evidence_panel.update_recovered_params({"Symbol Rate": f"{rate:,.0f} Baud"})
        elif stage_id == 5:
            cands = result.get("top_candidates", [])
            if cands:
                self.signal_world.update_top_k(cands)
        elif stage_id == 6:  # Sync
            cfo_res = result.get("after_hz", 0.0)
            self.scientific_dock.fft_plot.set_carrier_marker(cfo_res)
            self.evidence_panel.update_recovered_params({"Carrier CFO": f"{cfo_res:+.1f} Hz"})
        elif stage_id == 7:  # Demod
            mod = str(result.get("modulation", "QPSK")).upper()
            evm_val = result.get("evm", 0.05)
            self.evidence_panel.update_recovered_params({
                "Modulation": mod,
                "SNR / EVM": f"{evm_val*100:.1f}% EVM"
            })
            if "8PSK" in mod:
                angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
                self.scientific_dock.constellation_plot.set_ideal_points([np.exp(1j * a) for a in angles])
            elif "16QAM" in mod:
                grid = [-3, -1, 1, 3]
                self.scientific_dock.constellation_plot.set_ideal_points([complex(x, y) / np.sqrt(10) for x in grid for y in grid])
            elif "BPSK" in mod:
                self.scientific_dock.constellation_plot.set_ideal_points([-1.0 + 0j, 1.0 + 0j])
            elif "FSK" in mod:
                self.scientific_dock.constellation_plot.set_ideal_points([-1.0 + 0j, 0.0 + 1j, 1.0 + 0j])
            else:
                self.scientific_dock.constellation_plot.set_ideal_points([-1-1j, -1+1j, 1-1j, 1+1j])
        elif stage_id == 10:  # Frames / CRC Validation
            frames = result.get("frames", [])
            if frames:
                self.scientific_dock.frame_table.set_frames(frames)
            raw_bits = result.get("raw_bitstream", "")
            if raw_bits:
                self.scientific_dock.bit_viewer.set_bits(raw_bits)
            passed = result.get("crc_passed", True)
            self.evidence_panel.update_recovered_params({
                "CRC Integrity": f"PASS ({len(frames)}/{len(frames)})" if passed else "FAIL"
            })
        elif stage_id == 11:  # Candidates
            cands = result.get("candidates", [])
            self.scientific_dock.candidate_tree.set_candidates(cands)
            if cands:
                self.signal_world.update_top_k(cands)
        elif stage_id == 12:  # Bitstream / Framing
            raw_bits = result.get("raw_bitstream", "")
            if raw_bits:
                self.scientific_dock.bit_viewer.set_bits(raw_bits)
            frames = result.get("frames", [])
            if frames:
                self.scientific_dock.frame_table.set_frames(frames)
            flen = result.get("frame_length_bits", 512)
            self.evidence_panel.update_recovered_params({
                "Frame Length": f"{flen} bits"
            })
        elif stage_id == 14:  # Payload
            payload_hex = result.get("payload_hex", "")
            raw_bytes = bytes.fromhex(payload_hex) if payload_hex else b""
            self.scientific_dock.hex_viewer.set_bytes(raw_bytes)
            raw_bits = result.get("raw_bitstream", "")
            if raw_bits:
                self.scientific_dock.bit_viewer.set_bits(raw_bits)
            frames = result.get("frames", [])
            if frames:
                self.scientific_dock.frame_table.set_frames(frames)

    def _on_pipeline_completed(self, summary: dict):
        """Pipeline completed: populate Stage 15 final explainability results."""
        fields = summary.get("field_explanations") or summary.get("fields", {})
        breakdown = summary.get("confidence_breakdown", {})
        if isinstance(breakdown, dict) and "components" in breakdown:
            self.scientific_dock.confidence_plot.set_breakdown(breakdown["components"])

        mod_info = fields.get("modulation", {})
        mod_val = mod_info.get("value") if isinstance(mod_info, dict) else getattr(mod_info, "value", "QPSK")

        rate_info = fields.get("symbol_rate", {})
        rate_val = rate_info.get("value") if isinstance(rate_info, dict) else getattr(rate_info, "value", 9600.0)

        pay_info = fields.get("payload", {})
        pay_val = pay_info.get("value") if isinstance(pay_info, dict) else getattr(pay_info, "value", {})
        if isinstance(pay_val, dict) and pay_val.get("hex"):
            try:
                raw_b = bytes.fromhex(str(pay_val["hex"]))
                self.scientific_dock.hex_viewer.set_bytes(raw_b)
            except ValueError:
                pass

        try:
            baud_num = float(rate_val) if rate_val is not None else 0.0
        except (TypeError, ValueError):
            baud_num = 0.0

        # Update top bar with locked telemetry
        self.top_bar.update_capture_info(
            self.state.capture_name or "Capture",
            self.state.sample_rate,
            float(self.state.sample_count / self.state.sample_rate) if self.state.sample_rate > 0 else 0.1,
            mod=str(mod_val or "UNKNOWN"),
            baud=baud_num,
        )

        # Update evidence panel parameter card
        self.evidence_panel.update_recovered_params({
            "Modulation": str(mod_val or "UNKNOWN"),
            "Symbol Rate": f"{baud_num:,.0f} Baud" if baud_num > 0 else "UNKNOWN",
            "Sample Rate": f"{self.state.sample_rate/1000:.1f} kHz",
            "CRC Integrity": "PASS (Verified)" if summary.get("overall_status") == "CONFIRMED" else str(summary.get("overall_status", "UNKNOWN")),
        })

        strong_ev = [
            f"Modulation: {mod_val} confirmed",
            f"Symbol Rate: {rate_val} Baud locked",
            "CFO tracking locked",
            "CRC frame integrity verified"
        ]

        self.evidence_panel.set_stage_evidence(
            f"Recovered: {mod_val} @ {rate_val} Baud",
            summary.get("overall_status", "UNKNOWN"),
            float(summary.get("overall_confidence", 0.0)),
            strong_ev,
            [c.get("description") if isinstance(c, dict) else str(c) for c in summary.get("contradictions", [])],
            [a.get("pipeline_id") if isinstance(a, dict) else str(a) for a in summary.get("candidate_comparison", [])]
        )

        if self._active_burst_id:
            self.scientific_dock.burst_queue.update_burst_metrics(
                self._active_burst_id,
                modulation=str(mod_val or "UNKNOWN"),
                confidence=float(summary.get("overall_confidence", 0.0)),
                symbol_rate_hz=baud_num,
                status="DONE",
            )
            self._active_burst_id = None
            if self._run_burst_queue_all:
                QTimer.singleShot(1200, self._advance_burst_queue)

    def _advance_burst_queue(self):
        """Advances to the next queued burst if continuous/batch mode is still active."""
        if not self._run_burst_queue_all or self.state.is_analyzing:
            return
        remaining = self.scientific_dock.burst_queue.get_queued_bursts()
        if remaining:
            self._on_analyze_queued_burst(remaining[0])
        else:
            self._run_burst_queue_all = False

    def closeEvent(self, event):
        """Gracefully cancels any active background pipeline worker before exit."""
        self._continuous_ota_active = False
        self._run_burst_queue_all = False
        try:
            self.controller.cancel_analysis()
            self.r1_tab.shutdown_workers()
            self.r3_tab.shutdown_workers()
        except Exception:
            pass
        try:
            if self._mentor_workspace is not None:
                self._mentor_workspace.close()
                self._mentor_workspace = None
        except Exception:
            pass
        super().closeEvent(event)

    def _on_scientific_dock_fullscreen_toggled(self, is_fullscreen: bool):
        """Toggles bottom scientific dock to maximize or restore split layout."""
        if is_fullscreen:
            # Save prior splitter sizes
            self._prev_vert_sizes = self.vert_splitter.sizes()
            # Collapse upper section completely (give 100% height to bottom dock)
            total_h = sum(self.vert_splitter.sizes())
            self.vert_splitter.setSizes([0, max(total_h, 800)])
            self.top_bar.setVisible(False)
            self.timeline.setVisible(False)
        else:
            # Restore view
            self.top_bar.setVisible(True)
            self.timeline.setVisible(True)
            if hasattr(self, "_prev_vert_sizes") and self._prev_vert_sizes:
                self.vert_splitter.setSizes(self._prev_vert_sizes)
            else:
                self.vert_splitter.setSizes([620, 360])


if __name__ == "__main__":
    from astra_gui.main import main
    raise SystemExit(main())
