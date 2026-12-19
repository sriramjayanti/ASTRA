"""
Component styles and UI formatting constants for ASTRA GUI.
"""

from .theme_manager import ThemeManager


def get_badge_stylesheet(status_str: str) -> str:
    tm = ThemeManager.get_instance()
    color = tm.get_status_color(status_str)
    return f"""
    QLabel {{
        background-color: {color}22;
        color: {color};
        border: 1px solid {color};
        border-radius: 4px;
        padding: 2px 8px;
        font-weight: bold;
        font-size: 11px;
    }}
    """


def get_card_stylesheet(highlight: bool = False) -> str:
    tm = ThemeManager.get_instance()
    bg = tm.get_color_hex("background_elevated" if highlight else "background_panel")
    border = tm.get_color_hex("primary_cyan" if highlight else "border_subtle")
    return f"""
    QFrame {{
        background-color: {bg};
        border: 1px solid {border};
        border-radius: 6px;
        padding: 8px;
    }}
    """


def get_monospace_stylesheet() -> str:
    tm = ThemeManager.get_instance()
    mono = tm.fonts.get("monospace", "Consolas, monospace")
    text_c = tm.get_color_hex("text_monospace", "#64dfdf")
    bg = tm.get_color_hex("background_deep", "#0a0c10")
    return f"""
    font-family: {mono};
    color: {text_c};
    background-color: {bg};
    font-size: 11px;
    """


SEMANTIC_BADGE_COLORS = {
    "pass": ("#E6F4EA", "#2E6F40", "#C5E2CE"),
    "warn": ("#FEF7E0", "#8A6116", "#F3E2AE"),
    "fail": ("#FCE8E6", "#9A3B36", "#F2CFCB"),
    "neutral": ("#F1F5F9", "#475569", "#E2E8F0"),
}


def get_semantic_badge_style(kind: str = "neutral") -> str:
    """Returns QSS for semantic pill badges (pass, warn, fail, neutral)."""
    bg, fg, border = SEMANTIC_BADGE_COLORS.get(kind, SEMANTIC_BADGE_COLORS["neutral"])
    return (
        f"background-color: {bg}; color: {fg}; border: 1px solid {border}; "
        "border-radius: 999px; padding: 2px 9px; font-size: 11px; font-weight: 600;"
    )
