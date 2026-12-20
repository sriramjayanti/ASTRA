"""R5 internationalisation for the PySide6 workstation.

Translations live in ``astra_gui/i18n/{en,te,hi}.json``.  The manager supports
both explicit keys (for new R5/onboarding strings) and exact English phrases
(for the existing R1-R4 screens) so a language switch refreshes every widget
without rebuilding the UI or losing session state.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from PySide6.QtCore import QObject, Qt, Signal
from .r5_state import R5State
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QAbstractButton,
    QComboBox,
    QGroupBox,
    QLabel,
    QLineEdit,
    QMenu,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
)


class I18nManager(QObject):
    language_changed = Signal(str)

    _instance: "Optional[I18nManager]" = None
    LANGUAGES = ("en", "te", "hi")
    LANGUAGE_LABELS = {"en": "EN", "te": "తెలుగు", "hi": "हिन्दी"}

    def __init__(self) -> None:
        super().__init__()
        self._dir = Path(__file__).resolve().parents[2] / "i18n"
        self._catalog: Dict[str, Dict[str, Any]] = {}
        for lang in self.LANGUAGES:
            self._catalog[lang] = self._load(lang)
        self._language = "en"
        try:
            saved = R5State.get("language", "en")
            if str(saved) in self._catalog:
                self._language = str(saved)
        except Exception:
            pass

    @classmethod
    def instance(cls) -> "I18nManager":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _load(self, lang: str) -> Dict[str, Any]:
        path = self._dir / f"{lang}.json"
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                data = {}
        except Exception:
            data = {}
        return {
            "locale": data.get("locale", {"en": "en-IN", "te": "te-IN", "hi": "hi-IN"}.get(lang, "en-IN")),
            "phrases": dict(data.get("phrases") or {}),
            "keys": dict(data.get("keys") or {}),
        }

    @property
    def language(self) -> str:
        return self._language

    def locale(self) -> str:
        return str(self._catalog.get(self._language, {}).get("locale", "en-IN"))

    def set_language(self, lang: str, persist: bool = True) -> None:
        if lang not in self._catalog:
            lang = "en"
        if persist:
            try:
                R5State.set("language", lang)
            except Exception:
                pass
        if lang == self._language:
            return
        self._language = lang
        self.language_changed.emit(lang)

    # ---- explicit keys -------------------------------------------------
    def t(self, key: str, default: Optional[str] = None) -> str:
        entry = self._catalog.get(self._language, {})
        val = (entry.get("keys") or {}).get(key)
        if val is None:
            val = (self._catalog.get("en", {}).get("keys") or {}).get(key, default)
        return str(val if val is not None else (default if default is not None else key))

    def tf(self, key: str, **kwargs: Any) -> str:
        text = self.t(key)
        try:
            return text.format(**kwargs)
        except Exception:
            return text

    # ---- English phrase lookup (existing R1-R4 screens) ----------------
    def text(self, english: str) -> str:
        if not english:
            return english
        entry = self._catalog.get(self._language, {})
        val = (entry.get("phrases") or {}).get(english)
        if val is not None:
            return str(val)
        return english

    # ---- recursive widget refresh -------------------------------------
    def retranslate(self, root: Any) -> None:
        if root is None:
            return
        try:
            if hasattr(root, "windowTitle") and hasattr(root, "setWindowTitle"):
                wt = root.property("_i18n_en_wt")
                if wt is None:
                    wt = root.windowTitle()
                    if wt:
                        root.setProperty("_i18n_en_wt", wt)
                if wt:
                    root.setWindowTitle(self._language_text(str(wt)))
        except Exception:
            pass
        try:
            objects = root.findChildren(QObject)
        except Exception:
            objects = []
        if hasattr(root, "text") or hasattr(root, "placeholderText"):
            objects = [root] + list(objects)
        for obj in objects:
            try:
                if obj.property("_i18n_skip") is True:
                    continue
                if isinstance(obj, (QLabel, QAbstractButton, QGroupBox)):
                    if isinstance(obj, QGroupBox):
                        src = obj.property("_i18n_en_title")
                        if not src:
                            src = obj.title()
                            obj.setProperty("_i18n_en_title", src)
                        obj.setTitle(self._language_text(src))
                    else:
                        src = obj.property("_i18n_en")
                        if src is None or obj.text() == "":
                            src = obj.text()
                            obj.setProperty("_i18n_en", src)
                        obj.setText(self._language_text(str(src)))
                elif isinstance(obj, QLineEdit):
                    src = obj.property("_i18n_en_ph")
                    if src is None:
                        src = obj.placeholderText()
                        obj.setProperty("_i18n_en_ph", src)
                    obj.setPlaceholderText(self._language_text(str(src)))
                elif isinstance(obj, QComboBox):
                    srcs = obj.property("_i18n_en_items")
                    if srcs is None:
                        srcs = [obj.itemText(i) for i in range(obj.count())]
                        obj.setProperty("_i18n_en_items", srcs)
                    obj.blockSignals(True)
                    try:
                        for i, s in enumerate(srcs or []):
                            if i < obj.count():
                                obj.setItemText(i, self._language_text(str(s)))
                    finally:
                        obj.blockSignals(False)
                elif isinstance(obj, QTabWidget):
                    tabs = obj.property("_i18n_en_tabs")
                    if tabs is None:
                        tabs = [obj.tabText(i) for i in range(obj.count())]
                        obj.setProperty("_i18n_en_tabs", tabs)
                    for i, s in enumerate(tabs or []):
                        if i < obj.count():
                            obj.setTabText(i, self._language_text(str(s)))
                elif isinstance(obj, (QMenu, QAction)):
                    src = obj.property("_i18n_en_act")
                    if src is None:
                        src = obj.text() if isinstance(obj, QAction) else obj.title()
                        obj.setProperty("_i18n_en_act", src)
                    if isinstance(obj, QAction):
                        obj.setText(self._language_text(str(src)))
                    else:
                        obj.setTitle(self._language_text(str(src)))
                elif isinstance(obj, QTableWidget):
                    headers = obj.property("_i18n_en_headers")
                    if headers is None:
                        headers = [obj.horizontalHeaderItem(i).text() if obj.horizontalHeaderItem(i) else ""
                                   for i in range(obj.columnCount())]
                        obj.setProperty("_i18n_en_headers", headers)
                    for c, s in enumerate(headers or []):
                        item = obj.horizontalHeaderItem(c)
                        if item is not None:
                            item.setText(self._language_text(str(s)))
                    for r in range(obj.rowCount()):
                        for c in range(obj.columnCount()):
                            item = obj.item(r, c)
                            if item is None:
                                continue
                            src = item.data(Qt.UserRole + 17)
                            if src is None:
                                src = item.text()
                                item.setData(Qt.UserRole + 17, src)
                            item.setText(self._language_text(str(src)))
            except Exception:
                continue

    def _language_text(self, english: str) -> str:
        if self._language == "en":
            return english
        # exact phrase first
        out = self.text(english)
        if out != english:
            return out
        # conservative prefix/segment translation for dynamic banners such as
        # "Active Capture: <name>" or "Batch complete: 50/50 ...".
        for sep in (":", " — ", " - "):
            if sep in english:
                head, rest = english.split(sep, 1)
                head_with_sep = head + sep
                th = self.text(head_with_sep)
                if th != head_with_sep:
                    return th + rest
                th2 = self.text(head)
                if th2 != head:
                    return th2 + sep + rest
        return out


def tr_text(text: str) -> str:
    return I18nManager.instance().text(text)


def set_tr_text(obj: Any, english_text: str) -> None:
    """Set translated text on a widget while preserving its English key for future retranslations."""
    try:
        obj.setProperty("_i18n_en", english_text)
        obj.setText(tr_text(english_text))
    except Exception:
        pass


def make_tr_item(english_text: str) -> QTableWidgetItem:
    """Create a QTableWidgetItem that preserves its English key for future retranslations."""
    item = QTableWidgetItem(tr_text(english_text))
    item.setData(Qt.UserRole + 17, english_text)
    return item


def tr(key: str, default: Optional[str] = None) -> str:
    return I18nManager.instance().t(key, default)


def trf(key: str, **kwargs: Any) -> str:
    return I18nManager.instance().tf(key, **kwargs)
