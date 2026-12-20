"""
Responsive layout helpers for ASTRA Phase-2 minimal UI (desktop + 360px narrow viewports).
"""

from typing import Any, List, Optional, Tuple
from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
    QWidgetItem,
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
    scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOn)
    scroll.setFrameShape(QFrame.NoFrame)

    content = QWidget()
    content.setObjectName("ScrollContent")
    lay = QVBoxLayout(content)
    lay.setContentsMargins(14, 14, 14, 14)
    lay.setSpacing(12)
    scroll.setWidget(content)
    return scroll, content, lay


class FlowLayout(QLayout):
    """Wrapping row layout used for toolbars/control rows on 360px screens."""

    def __init__(self, parent: Optional[QWidget] = None, margin: int = 0, h_spacing: int = 8, v_spacing: int = 6):
        super().__init__(parent)
        self._items: List[Any] = []
        self._h = h_spacing
        self._v = v_spacing
        self.setContentsMargins(margin, margin, margin, margin)

    def addItem(self, item) -> None:
        self._items.append(item)

    def addWidget(self, widget: QWidget, stretch: int = 0) -> None:
        self.addItem(QWidgetItem(widget))

    def addStretch(self, stretch: int = 0) -> None:
        from PySide6.QtWidgets import QSpacerItem

        self.addItem(QSpacerItem(1, 1, QSizePolicy.Expanding, QSizePolicy.Minimum))

    def count(self):
        return len(self._items)

    def itemAt(self, index: int):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self):
        return Qt.Orientations(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, width, 0), True)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, False)

    def sizeHint(self) -> QSize:
        return self.minimumSize()

    def minimumSize(self) -> QSize:
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        size += QSize(m.left() + m.right(), m.top() + m.bottom())
        return size

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        m = self.contentsMargins()
        eff = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y = eff.x(), eff.y()
        line_height = 0
        for item in self._items:
            hint = item.sizeHint()
            next_x = x + hint.width() + self._h
            if next_x - self._h > eff.right() and line_height > 0:
                x = eff.x()
                y = y + line_height + self._v
                next_x = x + hint.width() + self._h
                line_height = 0
            if not test_only:
                item.setGeometry(QRect(QPoint(x, y), hint))
            x = next_x
            line_height = max(line_height, hint.height())
        return y + line_height - rect.y() + m.bottom()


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
