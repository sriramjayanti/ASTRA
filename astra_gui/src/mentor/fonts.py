"""Font bootstrap for headless/offscreen rendering and deterministic screenshots.

On a normal Windows desktop Qt resolves 'Segoe UI' and 'Consolas' from the system.
When the offscreen QPA plugin is used (CI / automated UI verification), Qt cannot
find a font directory in the bundled PySide6 wheel and renders every glyph as a
box.  Loading the Windows system fonts explicitly keeps screenshots readable and
is a harmless no-op on a normal desktop session.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

_FONT_DIRS = [Path("C:/Windows/Fonts")]
_FONT_FILES = [
    "segoeui.ttf",
    "segoeuib.ttf",
    "segoeuii.ttf",
    "segoeuiz.ttf",
    "seguisb.ttf",
    "consola.ttf",
    "consolab.ttf",
]

_loaded = False


def ensure_app_fonts(force: bool = False) -> List[str]:
    """Ensures UI fonts are available; returns families added by this call."""
    global _loaded
    if _loaded and not force:
        return []
    added: List[str] = []
    try:
        from PySide6.QtGui import QFontDatabase

        families = set(QFontDatabase.families())
        if "Segoe UI" in families and "Consolas" in families:
            _loaded = True
            return []
        for directory in _FONT_DIRS:
            if not directory.is_dir():
                continue
            for name in _FONT_FILES:
                path = directory / name
                if not path.is_file():
                    continue
                font_id = QFontDatabase.addApplicationFont(str(path))
                if font_id >= 0:
                    for fam in QFontDatabase.applicationFontFamilies(font_id):
                        if fam not in added:
                            added.append(fam)
        _loaded = True
    except Exception:
        # Font bootstrap must never prevent the workspace from opening.
        _loaded = True
    return added
