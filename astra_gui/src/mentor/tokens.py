"""Shared visual tokens and status helpers for the Phase-2 Mentor Demonstration workspace.

The values mirror astra_gui/configs/theme.yaml so the mentor workspace reuses the
existing ASTRA observatory dark theme instead of introducing a second design system.
"""

from __future__ import annotations

from typing import Dict, Tuple

# Core palette (theme.yaml)
BG_DEEP = "#0a0c10"
BG_PANEL = "#12161f"
BG_SURFACE = "#181e2b"
BG_ELEVATED = "#212838"
BORDER = "#263043"
BORDER_BRIGHT = "#3b4a6b"

CYAN = "#00d2ff"
CYAN_GLOW = "#00f0ff"
GREEN = "#00f59b"
AMBER = "#ffbe0b"
RED = "#ff0055"
ORANGE = "#fb5607"
VIOLET = "#9d4edd"
BLUE = "#3a86ff"

TEXT = "#f0f4fc"
TEXT_SECONDARY = "#9bb0cf"
TEXT_MUTED = "#5d6d88"
MONO = "#64dfdf"

SERIES_COLORS = [CYAN, VIOLET, GREEN, AMBER, BLUE, ORANGE, "#f72585", "#4cc9f0"]

# Canonical requirement statuses allowed by the specification.
VALID_STATUSES = ["VERIFIED", "PARTIAL", "FAILED", "NOT TESTED", "RUNNING"]

# Normalized status -> (foreground color, icon/glyph)
STATUS_COLORS: Dict[str, str] = {
    "VERIFIED": GREEN,
    "PARTIAL": AMBER,
    "FAILED": RED,
    "NOT TESTED": TEXT_MUTED,
    "RUNNING": CYAN,
    "PASS": GREEN,
    "FAIL": RED,
    "UNKNOWN": TEXT_MUTED,
}

STATUS_GLYPHS: Dict[str, str] = {
    "VERIFIED": "●",
    "PARTIAL": "◐",
    "FAILED": "✕",
    "NOT TESTED": "○",
    "RUNNING": "◌",
    "PASS": "●",
    "FAIL": "✕",
    "UNKNOWN": "○",
}


def status_color(status: str) -> str:
    return STATUS_COLORS.get(str(status).upper().strip(), TEXT_MUTED)


def status_glyph(status: str) -> str:
    return STATUS_GLYPHS.get(str(status).upper().strip(), "○")


def status_text(status: str) -> str:
    """Returns an icon+text label, e.g. '● VERIFIED'."""
    s = str(status).upper().strip() or "NOT TESTED"
    return f"{status_glyph(s)} {s}"


def status_badge_style(status: str) -> str:
    """Returns a compact pill stylesheet for a status string."""
    color = status_color(status)
    return (
        f"QLabel {{ background-color: {color}22; color: {color}; "
        f"border: 1px solid {color}; border-radius: 9px; padding: 2px 9px; "
        f"font-weight: 700; font-size: 11px; }}"
    )


def pass_fail_style(ok: bool) -> str:
    return status_badge_style("PASS" if ok else "FAIL")
