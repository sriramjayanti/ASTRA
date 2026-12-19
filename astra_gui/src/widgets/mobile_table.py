"""R5: convert wide QTableWidgets into stacked key-value cards on narrow screens."""
from __future__ import annotations

import html
from typing import Optional

from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import QLabel, QTableWidget, QVBoxLayout


class MobileTableCards(QObject):
    def __init__(self, table: QTableWidget, parent: Optional[QObject] = None) -> None:
        super().__init__(parent or table)
        self.table = table
        self.label = QLabel(table.parentWidget())
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.RichText)
        self.label.setStyleSheet(
            "background:#FFFFFF; color:#1E293B; border:1px solid #E2E8F0; border-radius:8px; padding:8px;"
        )
        self.label.setVisible(False)
        self._inserted = False
        parent_widget = table.parentWidget()
        layout = parent_widget.layout() if parent_widget is not None else None
        if layout is not None:
            idx = layout.indexOf(table)
            if idx >= 0:
                layout.insertWidget(idx, self.label)
                self._inserted = True
        # Refresh whenever the table model changes.
        model = table.model()
        if model is not None:
            for sig in (getattr(model, "dataChanged", None), getattr(model, "rowsInserted", None),
                        getattr(model, "rowsRemoved", None), getattr(model, "headerDataChanged", None),
                        getattr(model, "modelReset", None)):
                if sig is not None:
                    try:
                        sig.connect(self.refresh)
                    except Exception:
                        pass

    def _headers(self) -> list[str]:
        out = []
        for c in range(self.table.columnCount()):
            item = self.table.horizontalHeaderItem(c)
            out.append(item.text() if item is not None else f"Column {c + 1}")
        return out

    def refresh(self, *_args) -> None:
        try:
            self._refresh()
        except Exception:
            # Table may already be deleted during application teardown.
            return

    def _refresh(self) -> None:
        headers = self._headers()
        parts = []
        for r in range(self.table.rowCount()):
            rows = []
            for c in range(self.table.columnCount()):
                item = self.table.item(r, c)
                value = item.text() if item is not None else ""
                if value == "":
                    continue
                h = html.escape(headers[c] if c < len(headers) else "")
                v = html.escape(value)
                rows.append(f'<span style="color:#64748B;font-size:11px;">{h}</span> '
                            f'<span style="color:#1E293B;font-weight:600;">{v}</span>')
            if rows:
                parts.append('<div style="border:1px solid #E2E8F0;border-radius:8px;'
                             'padding:8px;margin-bottom:6px;background:#FFFFFF;">'
                             + "<br>".join(rows) + "</div>")
        if not parts:
            parts.append('<div style="color:#64748B;">—</div>')
        self.label.setText("".join(parts))

    def update_mode(self, narrow: bool) -> None:
        if not self._inserted:
            return
        self.label.setVisible(narrow)
        self.table.setVisible(not narrow)
        if narrow:
            self.refresh()
