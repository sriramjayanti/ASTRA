"""
ASTRA Login-First Entry Screen.
Requires valid username and password (with Show Password toggle) before opening
the Analyst or Admin workspace. Supports ONLY Analyst and Admin roles.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)


class LoginScreenWidget(QWidget):
    """Centered minimal login card shown as the first screen on app startup."""

    login_submitted = Signal(str, str)  # (username, password)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._build_ui()

    def _build_ui(self) -> None:
        root_outer = QVBoxLayout(self)
        root_outer.setContentsMargins(0, 0, 0, 0)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
        scroll.setFrameShape(QFrame.NoFrame)
        root_outer.addWidget(scroll)

        container = QWidget()
        container.setObjectName("ScrollContent")
        scroll.setWidget(container)

        outer = QVBoxLayout(container)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.addStretch(1)

        row = QHBoxLayout()
        row.addStretch(1)

        card = QFrame()
        card.setObjectName("Card")
        card.setMinimumWidth(320)
        card.setMaximumWidth(420)
        lay = QVBoxLayout(card)
        lay.setContentsMargins(24, 24, 24, 24)
        lay.setSpacing(12)

        # Brand header
        brand_row = QHBoxLayout()
        brand_row.setSpacing(10)
        rf_badge = QLabel("RF")
        rf_badge.setFixedSize(34, 34)
        rf_badge.setAlignment(Qt.AlignCenter)
        rf_badge.setStyleSheet(
            "background-color: #334155; color: #FFFFFF; border-radius: 8px; "
            "font-family: Consolas, monospace; font-weight: 700; font-size: 13px;"
        )
        brand_row.addWidget(rf_badge)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        t_lbl = QLabel("ASTRA")
        t_lbl.setStyleSheet("font-size: 18px; font-weight: 700; color: #1E293B;")
        s_lbl = QLabel("Phase 2 Sign In · Analyst & Admin")
        s_lbl.setObjectName("MutedLabel")
        title_col.addWidget(t_lbl)
        title_col.addWidget(s_lbl)
        brand_row.addLayout(title_col, 1)
        lay.addLayout(brand_row)

        # Username
        u_lbl = QLabel("Username / Email")
        u_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #64748B;")
        lay.addWidget(u_lbl)

        self.user_input = QLineEdit()
        self.user_input.setPlaceholderText("Enter username (e.g. analyst or admin)")
        self.user_input.setMinimumHeight(40)
        self.user_input.returnPressed.connect(self._on_submit)
        lay.addWidget(self.user_input)

        # Password + Show Password toggle
        p_lbl = QLabel("Password")
        p_lbl.setStyleSheet("font-size: 12px; font-weight: 600; color: #64748B;")
        lay.addWidget(p_lbl)

        self.pass_input = QLineEdit()
        self.pass_input.setEchoMode(QLineEdit.Password)
        self.pass_input.setPlaceholderText("Enter your password")
        self.pass_input.setMinimumHeight(40)
        self.pass_input.returnPressed.connect(self._on_submit)
        lay.addWidget(self.pass_input)

        self.show_pass_chk = QCheckBox("Show password")
        self.show_pass_chk.setStyleSheet("color: #64748B; font-size: 12px;")
        self.show_pass_chk.toggled.connect(self._on_toggle_password)
        lay.addWidget(self.show_pass_chk)

        # Inline error / status banner
        self.error_banner = QLabel("")
        self.error_banner.setVisible(False)
        self.error_banner.setWordWrap(True)
        lay.addWidget(self.error_banner)

        # Single Sign In button (no quick-bypass role buttons)
        self.btn_signin = QPushButton("Sign In")
        self.btn_signin.setObjectName("PrimaryButton")
        self.btn_signin.setMinimumHeight(42)
        self.btn_signin.clicked.connect(self._on_submit)
        lay.addWidget(self.btn_signin)

        note = QLabel("Credentials verified via .env & bcrypt · Two roles: Analyst, Admin")
        note.setObjectName("MutedLabel")
        note.setAlignment(Qt.AlignCenter)
        note.setWordWrap(True)
        lay.addWidget(note)

        row.addWidget(card, 1)
        row.addStretch(1)
        outer.addLayout(row)
        outer.addStretch(1)

    def _on_toggle_password(self, checked: bool) -> None:
        self.pass_input.setEchoMode(QLineEdit.Normal if checked else QLineEdit.Password)

    def _on_submit(self) -> None:
        uname = self.user_input.text().strip()
        pwd = self.pass_input.text()
        if not uname or len(uname) > 64:
            self.show_error("Validation Error: Please enter a valid username (1–64 characters).", "fail")
            return
        if not pwd:
            self.show_error("Validation Error: Please enter your password.", "fail")
            return
        self.error_banner.setVisible(False)
        self.login_submitted.emit(uname, pwd)

    def show_error(self, msg: str, kind: str = "fail") -> None:
        from astra_gui.src.core.i18n import tr_text
        styles = {
            "fail": "background-color: #FCE8E6; color: #9A3B36; border: 1px solid #F2CFCB;",
            "warn": "background-color: #FEF7E0; color: #8A6116; border: 1px solid #F3E2AE;",
        }
        self.error_banner.setText(tr_text(msg))
        self.error_banner.setStyleSheet(styles.get(kind, styles["fail"]) + " border-radius: 8px; padding: 9px;")
        self.error_banner.setVisible(True)

    def clear_fields(self) -> None:
        self.pass_input.clear()
        self.show_pass_chk.setChecked(False)
        self.error_banner.setVisible(False)
