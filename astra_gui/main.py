"""ASTRA Desktop Workstation Entry Point.
Run:
    python -m astra_gui.main
    python -m astra_gui.main --mentor
or:
    python astra_gui/main.py

`--mentor` (or ASTRA_MENTOR_DEMO=1) opens the PHASE 2 — MENTOR DEMONSTRATION
workspace immediately; the normal launch opens the ASTRA workstation.
"""

import sys
import os

# Add root project path to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def _show_startup_splash(app):
    """Shows a lightweight splash while model/plotting modules are imported.

    Importing PyQtGraph/OpenGL/SciPy and the R4 API takes several seconds on a
    cold start.  Showing feedback immediately avoids the window looking frozen.
    """
    try:
        from PySide6.QtCore import Qt
        from PySide6.QtGui import QColor, QPainter, QPixmap
        from PySide6.QtWidgets import QSplashScreen

        pm = QPixmap(560, 210)
        pm.fill(QColor("#F7F8FA"))
        painter = QPainter(pm)
        painter.setPen(QColor("#1E293B"))
        font = painter.font()
        font.setPointSize(18)
        font.setBold(True)
        painter.setFont(font)
        painter.drawText(34, 74, "ASTRA Phase 2")
        font.setPointSize(11)
        font.setBold(False)
        painter.setFont(font)
        painter.setPen(QColor("#64748B"))
        painter.drawText(34, 108, "Starting the R1–R4 workstation…")
        painter.drawText(34, 136, "Loading models and reports. This takes a few seconds.")
        painter.end()
        splash = QSplashScreen(pm)
        splash.show()
        app.processEvents()
        return splash
    except Exception:
        return None


def main(argv=None):
    raw_args = list(sys.argv[1:] if argv is None else argv)
    env_mentor = str(os.environ.get("ASTRA_MENTOR_DEMO", "")).strip().lower() in {"1", "true", "yes", "on"}
    mentor = ("--mentor" in raw_args) or env_mentor
    # Qt must not see our custom flag; strip it before constructing QApplication.
    qt_argv = [sys.argv[0]] + [a for a in raw_args if a != "--mentor"]

    # Create Qt and show an immediate startup indicator before importing the
    # heavy visualization/model modules.
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance()
    if app is None:
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )
        app = QApplication(qt_argv)
    splash = _show_startup_splash(app)
    try:
        from astra_gui.src.app.application import create_application, create_mentor_application

        if mentor:
            app, window = create_mentor_application(qt_argv)
        else:
            app, window = create_application(qt_argv)
    finally:
        if splash is not None:
            splash.close()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
