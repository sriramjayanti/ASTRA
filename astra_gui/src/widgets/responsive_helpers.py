"""
Responsive layout helpers for ASTRA Phase-2 minimal UI (desktop + 360px narrow viewports).
"""

from typing import List, Optional, Tuple
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..theme.styles import get_semantic_badge_style


def make_badge(text: str, kind: str = "neutral") -> QLabel:
    lbl = QLabel(text)
    lbl.setStyleSheet(get_semantic_badge_style(kind))
    lbl.setSizePolicy(lbl.sizePolicy().horizontalPolicy(), lbl.sizePolicy().verticalPolicy())
    return lbl


def make_card(title: str = "", badge: Optional[QLabel] = None) -> Tuple[QFrame, QVBoxLayout]:
    card = QFrame()
    card.setObjectName("Card")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(14, 14, 14, 14)
    lay.setSpacing(10)
    if title or badge is not None:
        hdr = QHBoxLayout()
        hdr.setSpacing(8)
        if title:
            t_lbl = QLabel(title.upper())
            t_lbl.setObjectName("CardHeader")
            t_lbl.setWordWrap(True)
            hdr.addWidget(t_lbl, 1)
        if badge is not None:
            hdr.addWidget(badge, 0, Qt.AlignRight)
        lay.addLayout(hdr)
    return card, lay


def make_scroll_screen() -> Tuple[QScrollArea, QWidget, QVBoxLayout]:
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
    scroll.setFrameShape(QFrame.NoFrame)

    content = QWidget()
    content.setObjectName("ScrollContent")
    lay = QVBoxLayout(content)
    lay.setContentsMargins(14, 14, 14, 14)
    lay.setSpacing(12)
    scroll.setWidget(content)
    return scroll, content, lay


class ResponsivePair(QWidget):
    """Places 2 widgets side-by-side on desktop and stacks them vertically below 680px."""

    def __init__(self, left: QWidget, right: QWidget, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._left = left
        self._right = right
        self._stacked: Optional[bool] = None
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(12)
        self._relayout(False)

    def _relayout(self, stacked: bool) -> None:
        if self._stacked is stacked:
            return
        self._stacked = stacked
        self._grid.removeWidget(self._left)
        self._grid.removeWidget(self._right)
        if stacked:
            self._grid.addWidget(self._left, 0, 0)
            self._grid.addWidget(self._right, 1, 0)
            self._grid.setColumnStretch(0, 1)
            self._grid.setColumnStretch(1, 0)
        else:
            self._grid.addWidget(self._left, 0, 0)
            self._grid.addWidget(self._right, 0, 1)
            self._grid.setColumnStretch(0, 1)
            self._grid.setColumnStretch(1, 1)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._relayout(self.width() < 640)


class ResponsiveKPIStrip(QWidget):
    """4-column KPI strip on desktop, 2x2 on medium, 1-col below 420px."""

    def __init__(self, cards: List[QWidget], parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._cards = cards
        self._cols: Optional[int] = None
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setSpacing(10)
        self._relayout(4)

    def _relayout(self, cols: int) -> None:
        if self._cols == cols:
            return
        self._cols = cols
        for w in self._cards:
            self._grid.removeWidget(w)
        for i, w in enumerate(self._cards):
            self._grid.addWidget(w, i // cols, i % cols)
        for c in range(4):
            self._grid.setColumnStretch(c, 1 if c < cols else 0)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        w = self.width()
        cols = 1 if w < 420 else (2 if w < 720 else 4)
        self._relayout(cols)
