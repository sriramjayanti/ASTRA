"""
ASTRA Desktop Application Launcher.
Initializes Qt application context, OpenGL surface format, high-DPI scaling, and shows MainWindow.
Also provides a fast standalone entry for the PHASE 2 — MENTOR DEMONSTRATION workspace.
"""

import sys
import os
from typing import Optional, Sequence, Tuple
from PySide6.QtWidgets import QApplication
from PySide6.QtCore import Qt
from PySide6.QtGui import QSurfaceFormat

from .main_window import ASTRAMainWindow


def _ensure_application(argv: Optional[Sequence[str]] = None) -> QApplication:
    """Creates (or reuses) the QApplication with ASTRA's display settings."""
    # Allow pyqtgraph GLViewWidget to manage its optimal OpenGL surface format.
    app = QApplication.instance()
    if app is None:
        # This must be called before the QApplication exists.
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
        app = QApplication(list(argv) if argv is not None else sys.argv)
    app.setApplicationName("ASTRA Signal Workstation")
    app.setOrganizationName("ASTRA Team")
    return app


def create_application(argv: Optional[Sequence[str]] = None) -> Tuple[QApplication, ASTRAMainWindow]:
    """Initializes PySide6 application and the normal ASTRA workstation."""
    app = _ensure_application(argv)
    window = ASTRAMainWindow()
    return app, window


def create_mentor_application(argv: Optional[Sequence[str]] = None):
    """Initializes PySide6 and opens the PHASE 2 — MENTOR DEMONSTRATION workspace.

    The heavy OpenGL workstation (and its pipeline models) is not constructed at
    startup; it is created lazily only if the mentor clicks OPEN WORKSTATION.
    """
    app = _ensure_application(argv)
    from ..mentor.workspace import MentorWorkspaceWindow

    window = MentorWorkspaceWindow(standalone=True)
    return app, window
