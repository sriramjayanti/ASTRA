"""R5: five-step, replayable first-run onboarding tour."""
from __future__ import annotations

from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core.i18n import I18nManager
from ..core.r5_state import R5State


class OnboardingDialog(QDialog):
    TOTAL_STEPS = 5

    def __init__(self, parent: Optional[QWidget] = None, start_step: int = 0) -> None:
        super().__init__(parent)
        self.setObjectName("OnboardingDialog")
        self.setWindowTitle("ASTRA")
        self.setModal(True)
        self.setMinimumWidth(360)
        self.setMaximumWidth(640)
        self._i18n = I18nManager.instance()
        self._step = max(0, min(self.TOTAL_STEPS - 1, int(start_step)))
        self._build_ui()
        self._i18n.language_changed.connect(self._refresh)
        self._refresh()

    def _build_ui(self) -> None:
        self.setStyleSheet(
            "QDialog#OnboardingDialog { background: #F7F8FA; }"
            "QFrame#Card { background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px; }"
        )
        outer = QVBoxLayout(self)
        outer.setContentsMargins(18, 18, 18, 18)
        card = QFrame()
        card.setObjectName("Card")
        lay = QVBoxLayout(card)
        lay.setContentsMargins(22, 20, 22, 20)
        lay.setSpacing(12)

        top = QHBoxLayout()
        self.step_lbl = QLabel("")
        self.step_lbl.setStyleSheet("color: #64748B; font-size: 12px; font-weight: 700;")
        top.addWidget(self.step_lbl)
        top.addStretch(1)
        self.skip_btn = QPushButton("")
        self.skip_btn.setObjectName("TourButton")
        self.skip_btn.setAccessibleName("Skip onboarding")
        self.skip_btn.setMinimumHeight(44)
        self.skip_btn.clicked.connect(self._finish)
        top.addWidget(self.skip_btn)
        lay.addLayout(top)

        self.title_lbl = QLabel("")
        self.title_lbl.setStyleSheet("color: #1E293B; font-size: 20px; font-weight: 700;")
        self.title_lbl.setWordWrap(True)
        lay.addWidget(self.title_lbl)

        self.body_lbl = QLabel("")
        self.body_lbl.setStyleSheet("color: #334155; font-size: 14px;")
        self.body_lbl.setWordWrap(True)
        self.body_lbl.setMinimumHeight(90)
        lay.addWidget(self.body_lbl)

        self.dots_lbl = QLabel("")
        self.dots_lbl.setAlignment(Qt.AlignCenter)
        self.dots_lbl.setStyleSheet("color: #2E6F40; font-size: 18px; letter-spacing: 4px;")
        lay.addWidget(self.dots_lbl)

        footer = QHBoxLayout()
        footer.addStretch(1)
        self.back_btn = QPushButton("")
        self.back_btn.setAccessibleName("Previous onboarding step")
        self.back_btn.setMinimumHeight(44)
        self.back_btn.setMinimumWidth(88)
        self.back_btn.clicked.connect(lambda: self._go(-1))
        footer.addWidget(self.back_btn)
        self.next_btn = QPushButton("")
        self.next_btn.setObjectName("PrimaryButton")
        self.next_btn.setAccessibleName("Next onboarding step")
        self.next_btn.setMinimumHeight(44)
        self.next_btn.setMinimumWidth(100)
        self.next_btn.clicked.connect(lambda: self._go(1))
        footer.addWidget(self.next_btn)
        lay.addLayout(footer)
        outer.addWidget(card)

    def _refresh(self, *_args) -> None:
        i = self._i18n
        n = self._step + 1
        self.step_lbl.setText(i.tf("onboard.step", n=n))
        self.title_lbl.setText(i.t(f"onboard.step.{n}.title"))
        self.body_lbl.setText(i.t(f"onboard.step.{n}.body"))
        self.dots_lbl.setText("● " * n + "○ " * (self.TOTAL_STEPS - n))
        self.skip_btn.setText(i.t("onboard.skip"))
        self.back_btn.setText(i.t("onboard.back"))
        self.next_btn.setText(i.t("onboard.finish") if self._step == self.TOTAL_STEPS - 1 else i.t("onboard.next"))
        self.skip_btn.setAccessibleName(i.t("onboard.skip"))
        self.back_btn.setAccessibleName(i.t("onboard.back"))
        self.next_btn.setAccessibleName(i.t("onboard.next"))
        self.back_btn.setEnabled(self._step > 0)

    def _go(self, delta: int) -> None:
        nxt = self._step + delta
        if nxt < 0:
            return
        if nxt >= self.TOTAL_STEPS:
            self._finish()
            return
        self._step = nxt
        self._refresh()

    def _finish(self) -> None:
        try:
            R5State.set("onboarding_done", "true")
        except Exception:
            pass
        self.accept()

    def closeEvent(self, event) -> None:
        try:
            R5State.set("onboarding_done", "true")
        except Exception:
            pass
        super().closeEvent(event)
