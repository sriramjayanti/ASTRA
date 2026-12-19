"""
ASTRA Desktop Workstation Entry Point.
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

from astra_gui.src.app.application import create_application, create_mentor_application


def main(argv=None):
    raw_args = list(sys.argv[1:] if argv is None else argv)
    env_mentor = str(os.environ.get("ASTRA_MENTOR_DEMO", "")).strip().lower() in {"1", "true", "yes", "on"}
    mentor = ("--mentor" in raw_args) or env_mentor
    # Qt must not see our custom flag; strip it before constructing QApplication.
    qt_argv = [sys.argv[0]] + [a for a in raw_args if a != "--mentor"]

    if mentor:
        app, window = create_mentor_application(qt_argv)
    else:
        app, window = create_application(qt_argv)
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
