"""Lightweight, dependency-free scientific charts for the Mentor workspace.

All charts are drawn with QPainter so they render identically under the desktop
Qt platform and the offscreen QPA plugin, never require a display server, and can
be embedded in scrollable layouts without the weight of matplotlib canvases.

Charts draw only the data handed to them: when no verified data is available they
paint an explicit "NO DATA" placeholder instead of a fake/decorative plot.
"""

from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import tokens as T


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------

def _qc(hex_color: str, alpha: int = 255) -> QColor:
    c = QColor(hex_color)
    c.setAlpha(max(0, min(255, int(alpha))))
    return c


def _font(px: int, bold: bool = False, mono: bool = False) -> QFont:
    f = QFont("Consolas" if mono else "Segoe UI")
    f.setPixelSize(max(6, int(px)))
    f.setBold(bool(bold))
    return f


def _as_float(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def _fmt_tick(value: float, decimals: int = 0) -> str:
    if decimals <= 0:
        if abs(value) >= 1000:
            return f"{value:,.0f}"
        return f"{value:.0f}"
    if abs(value) >= 100:
        return f"{value:.0f}"
    return f"{value:.{decimals}f}".rstrip("0").rstrip(".")


def _nice_ticks(lo: float, hi: float, target: int = 5) -> Tuple[float, float, List[float]]:
    """Expands [lo, hi] to nice tick boundaries and returns (lo, hi, ticks)."""
    if not math.isfinite(lo) or not math.isfinite(hi):
        return 0.0, 1.0, [0.0, 1.0]
    if hi <= lo:
        hi = lo + 1.0
    span = hi - lo
    raw_step = span / max(1, target)
    mag = 10.0 ** math.floor(math.log10(raw_step)) if raw_step > 0 else 1.0
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        step = mult * mag
        if span / step <= target + 0.5:
            break
    step = max(step, 1e-9)
    nice_lo = math.floor(lo / step) * step
    nice_hi = math.ceil(hi / step) * step
    ticks: List[float] = []
    val = nice_lo
    guard = 0
    while val <= nice_hi + step * 0.5 and guard < 64:
        ticks.append(round(val, 10))
        val += step
        guard += 1
    return nice_lo, nice_hi, ticks


def _decimals_for(step: float) -> int:
    if step >= 1:
        return 0
    if step >= 0.1:
        return 1
    if step >= 0.01:
        return 2
    return 3


def _text_w(font: QFont, text: str) -> int:
    return QFontMetrics(font).horizontalAdvance(text)


def _draw_pill(painter: QPainter, x: float, baseline: float, text: str, color: str,
               font: QFont, bg: str = T.BG_PANEL) -> float:
    """Draws a small label with a background so it stays readable over plot data."""
    fm = QFontMetrics(font)
    w = fm.horizontalAdvance(text)
    h = fm.height()
    rect = QRectF(x, baseline - fm.ascent() - 2, w + 10, h + 2)
    painter.setPen(Qt.NoPen)
    painter.setBrush(_qc(bg, 225))
    painter.drawRoundedRect(rect, 3, 3)
    painter.setPen(_qc(color))
    painter.setFont(font)
    painter.drawText(QPointF(x + 5, baseline), text)
    return rect.width()


class _ChartBase(QWidget):
    """Common chrome: dark rounded background, title, subtitle, legend, plot rect."""

    def __init__(self, title: str, subtitle: str = "", height: int = 320, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self._title = title
        self._subtitle = subtitle
        self._chart_height = int(height)
        self.setMinimumHeight(self._chart_height)
        self.setFixedHeight(self._chart_height)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self._no_data_text = "NO DATA — awaiting verified artifact"

    # -- public helpers -----------------------------------------------------
    def set_subtitle(self, subtitle: str) -> None:
        self._subtitle = subtitle or ""
        self.update()

    def has_data(self) -> bool:  # pragma: no cover - overridden
        return False

    def no_data_text(self) -> str:
        return self._no_data_text

    def _set_height(self, height: int) -> None:
        self._chart_height = max(200, int(height))
        self.setMinimumHeight(self._chart_height)
        self.setFixedHeight(self._chart_height)

    # -- painting -----------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setRenderHint(QPainter.TextAntialiasing, True)
        w, h = self.width(), self.height()
        if w < 10 or h < 10:
            return

        # Card surface
        painter.setPen(QPen(_qc("#1e2a3d"), 1))
        painter.setBrush(_qc("#0f141d"))
        painter.drawRoundedRect(QRectF(0.5, 0.5, w - 1, h - 1), 6, 6)

        if not self.has_data():
            self._paint_header(painter, [], 0)
            self._paint_no_data(painter)
            painter.end()
            return

        self._paint_chart(painter)
        painter.end()

    def _paint_header(self, painter: QPainter, legend_items: Sequence[Tuple[str, str, str]], top: int) -> int:
        """Draws title/subtitle/legend and returns the plot top y coordinate.

        legend_items: list of (label, color, kind) where kind is 'line' or 'box' or 'span'.
        """
        w = self.width()
        title_font = _font(13, bold=True)
        sub_font = _font(10)
        legend_font = _font(10)

        painter.setFont(title_font)
        painter.setPen(_qc(T.TEXT))
        painter.drawText(QPointF(16, 24), self._title)
        title_end = 16 + _text_w(title_font, self._title)

        if self._subtitle:
            painter.setFont(sub_font)
            painter.setPen(_qc(T.TEXT_SECONDARY))
            painter.drawText(QPointF(16, 41), self._subtitle)

        plot_top = 54
        if legend_items:
            swatch = 18
            gap = 6
            item_gap = 16
            widths = []
            for label, _color, _kind in legend_items:
                widths.append(swatch + gap + _text_w(legend_font, label))
            total = sum(widths) + item_gap * max(0, len(legend_items) - 1)
            avail_right = w - 16
            if total + 14 <= avail_right - (title_end + 14):
                x = avail_right - total
                self._draw_legend(painter, legend_items, x, 23, legend_font)
                plot_top = 56
            else:
                self._draw_legend(painter, legend_items, 16, 61, legend_font)
                plot_top = 74
        return plot_top

    def _draw_legend(self, painter: QPainter, items: Sequence[Tuple[str, str, str]], x: float,
                     baseline: float, font: QFont) -> float:
        swatch = 18
        gap = 6
        item_gap = 16
        cur_x = x
        for label, color, kind in items:
            if kind == "line":
                painter.setPen(QPen(_qc(color), 2.4))
                painter.drawLine(QPointF(cur_x, baseline - 4), QPointF(cur_x + swatch, baseline - 4))
                painter.setBrush(_qc(color))
                painter.setPen(Qt.NoPen)
                painter.drawEllipse(QPointF(cur_x + swatch * 0.5, baseline - 4), 2.6, 2.6)
            elif kind == "span":
                painter.setPen(QPen(_qc(color, 160), 1))
                painter.setBrush(_qc(color, 48))
                painter.drawRect(QRectF(cur_x, baseline - 13, swatch, 11))
            else:
                painter.setPen(Qt.NoPen)
                painter.setBrush(_qc(color))
                painter.drawRoundedRect(QRectF(cur_x, baseline - 12, swatch, 10), 2, 2)
            painter.setFont(font)
            painter.setPen(_qc(T.TEXT_SECONDARY))
            painter.drawText(QPointF(cur_x + swatch + gap, baseline), label)
            cur_x += swatch + gap + _text_w(font, label) + item_gap
        return cur_x

    def _paint_no_data(self, painter: QPainter) -> None:
        w, h = self.width(), self.height()
        text = self._no_data_text or "NO DATA"
        font = _font(11, bold=True)
        painter.setFont(font)
        painter.setPen(_qc(T.TEXT_MUTED))
        painter.drawText(QRectF(16, 64, w - 32, h - 80), Qt.AlignCenter | Qt.TextWordWrap, text)
        # subtle dashed frame inside plot area
        pen = QPen(_qc("#243248"), 1, Qt.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(QRectF(18, 66, w - 36, h - 82), 5, 5)

    def _paint_chart(self, painter: QPainter) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    # -- shared axis rendering ---------------------------------------------
    def _paint_axes(self, painter: QPainter, plot: QRectF, x_ticks: Sequence[Tuple[float, str]],
                    y_ticks: Sequence[Tuple[float, str]], x_label: str, y_label: str,
                    y_grid: bool = True, x_grid: bool = True) -> None:
        # grid
        if y_grid:
            for y, _lab in y_ticks:
                painter.setPen(QPen(_qc("#1c2738"), 1))
                painter.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
        if x_grid:
            for x, _lab in x_ticks:
                painter.setPen(QPen(_qc("#182231"), 1))
                painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))

        # axis lines
        painter.setPen(QPen(_qc(T.BORDER), 1))
        painter.drawLine(QPointF(plot.left(), plot.top()), QPointF(plot.left(), plot.bottom()))
        painter.drawLine(QPointF(plot.left(), plot.bottom()), QPointF(plot.right(), plot.bottom()))

        tick_font = _font(9)
        painter.setFont(tick_font)
        painter.setPen(_qc(T.TEXT_SECONDARY))
        for y, lab in y_ticks:
            painter.drawText(QRectF(plot.left() - 54, y - 8, 46, 16), Qt.AlignRight | Qt.AlignVCenter, lab)
        for x, lab in x_ticks:
            painter.drawText(QRectF(x - 34, plot.bottom() + 5, 68, 15), Qt.AlignHCenter | Qt.AlignTop, lab)

        label_font = _font(10, bold=True)
        painter.setFont(label_font)
        painter.setPen(_qc(T.TEXT_SECONDARY))
        if x_label:
            painter.drawText(QRectF(plot.left(), plot.bottom() + 22, plot.width(), 16),
                             Qt.AlignHCenter | Qt.AlignTop, x_label)
        if y_label:
            painter.save()
            painter.translate(13, plot.center().y())
            painter.rotate(-90)
            painter.drawText(QRectF(-plot.height() / 2, -8, plot.height(), 16),
                             Qt.AlignHCenter | Qt.AlignVCenter, y_label)
            painter.restore()

    def _plot_rect(self, top: int, left: int = 62, right: int = 18, bottom: int = 46) -> QRectF:
        w, h = self.width(), self.height()
        return QRectF(left, top, max(10, w - left - right), max(10, h - top - bottom))


# ---------------------------------------------------------------------------
# Line chart (Accuracy vs SNR, CRC vs SNR)
# ---------------------------------------------------------------------------

class LineChart(_ChartBase):
    """Multi-series line chart with optional target line and shaded region."""

    def __init__(self, title: str, subtitle: str = "", height: int = 320,
                 x_label: str = "", y_label: str = "Accuracy (%)",
                 y_min: float = 0.0, y_max: float = 100.0,
                 parent: Optional[QWidget] = None):
        super().__init__(title, subtitle, height, parent)
        self._series: List[Dict[str, Any]] = []
        self._target: Optional[Dict[str, Any]] = None
        self._shade: Optional[Dict[str, Any]] = None
        self._x_label = x_label
        self._y_label = y_label
        self._y_min = y_min
        self._y_max = y_max
        self._x_min: Optional[float] = None
        self._x_max: Optional[float] = None

    # -- data ---------------------------------------------------------------
    def set_data(self, series: Optional[Sequence[Dict[str, Any]]] = None,
                 target: Optional[Dict[str, Any]] = None,
                 shade: Optional[Dict[str, Any]] = None,
                 x_label: Optional[str] = None, y_label: Optional[str] = None,
                 y_min: Optional[float] = None, y_max: Optional[float] = None) -> None:
        norm: List[Dict[str, Any]] = []
        for idx, item in enumerate(series or []):
            pts: List[Tuple[float, float]] = []
            for pt in item.get("points", []) or []:
                if isinstance(pt, dict):
                    x = _as_float(pt.get("x"))
                    y = _as_float(pt.get("y", pt.get("value")))
                elif isinstance(pt, (tuple, list)) and len(pt) >= 2:
                    x = _as_float(pt[0])
                    y = _as_float(pt[1])
                else:
                    continue
                if x is not None and y is not None:
                    pts.append((x, y))
            pts.sort(key=lambda p: p[0])
            norm.append({
                "name": str(item.get("name", f"Series {idx + 1}")),
                "color": item.get("color") or T.SERIES_COLORS[idx % len(T.SERIES_COLORS)],
                "points": pts,
            })
        self._series = norm
        self._target = target if isinstance(target, dict) else None
        self._shade = shade if isinstance(shade, dict) else None
        if x_label is not None:
            self._x_label = x_label
        if y_label is not None:
            self._y_label = y_label
        if y_min is not None:
            self._y_min = y_min
        if y_max is not None:
            self._y_max = y_max
        self.update()

    def set_x_range(self, x_min: Optional[float], x_max: Optional[float]) -> None:
        self._x_min = x_min
        self._x_max = x_max
        self.update()

    def series(self) -> List[Dict[str, Any]]:
        return self._series

    def has_data(self) -> bool:
        return any(s["points"] for s in self._series)

    def _x_domain(self) -> Tuple[float, float]:
        xs = [p[0] for s in self._series for p in s["points"]]
        if self._shade:
            for key in ("xmin", "xmax", "x_min", "x_max"):
                v = _as_float(self._shade.get(key))
                if v is not None:
                    xs.append(v)
        if not xs:
            return 0.0, 1.0
        lo, hi = min(xs), max(xs)
        if self._x_min is not None:
            lo = min(lo, self._x_min)
        if self._x_max is not None:
            hi = max(hi, self._x_max)
        if hi <= lo:
            hi = lo + 1.0
        pad = (hi - lo) * 0.04
        return lo - pad, hi + pad

    def _paint_chart(self, painter: QPainter) -> None:
        legend = [(s["name"], s["color"], "line") for s in self._series if s["points"]]
        if self._target:
            legend.append((str(self._target.get("label", "Target")), str(self._target.get("color", T.AMBER)), "line"))
        plot_top = self._paint_header(painter, legend, 0)
        plot = self._plot_rect(plot_top)
        x_lo, x_hi = self._x_domain()

        ys = [p[1] for s in self._series for p in s["points"]]
        y_lo = self._y_min
        y_hi = self._y_max
        if ys:
            y_lo = min(y_lo, min(ys) - 3)
            y_hi = max(y_hi, max(ys) + 3)
        y_lo, y_hi, y_ticks = _nice_ticks(y_lo, y_hi, 5)
        if self._target is not None:
            tv = _as_float(self._target.get("value"))
            if tv is not None:
                y_lo = min(y_lo, tv - 2)
                y_hi = max(y_hi, tv + 2)
                y_lo, y_hi, y_ticks = _nice_ticks(y_lo, y_hi, 5)

        def sx(v: float) -> float:
            return plot.left() + (v - x_lo) / (x_hi - x_lo) * plot.width()

        def sy(v: float) -> float:
            return plot.bottom() - (v - y_lo) / (y_hi - y_lo) * plot.height()

        # Shaded target region (e.g. SNR >= 10 dB)
        if self._shade:
            sh_lo = _as_float(self._shade.get("xmin", self._shade.get("x_min")))
            sh_hi = _as_float(self._shade.get("xmax", self._shade.get("x_max")))
            if sh_lo is not None:
                if sh_hi is None:
                    sh_hi = x_hi
                rx1 = max(plot.left(), sx(sh_lo))
                rx2 = min(plot.right(), sx(sh_hi))
                if rx2 > rx1:
                    painter.setPen(Qt.NoPen)
                    painter.setBrush(_qc(T.CYAN, 16))
                    painter.drawRect(QRectF(rx1, plot.top(), rx2 - rx1, plot.height()))
                    painter.setPen(QPen(_qc(T.CYAN, 70), 1, Qt.DashLine))
                    painter.drawLine(QPointF(rx1, plot.top()), QPointF(rx1, plot.bottom()))
                    label = str(self._shade.get("label", ""))
                    if label:
                        font = _font(9, bold=True)
                        tw = _text_w(font, label)
                        if rx2 - rx1 > tw + 14:
                            painter.setFont(font)
                            painter.setPen(_qc(T.CYAN, 210))
                            painter.drawText(QPointF(rx1 + 7, plot.top() + 15), label)

        # x ticks: prefer the actual measured SNR points
        xs_sorted: List[float] = []
        for s in self._series:
            for x, _y in s["points"]:
                if all(abs(x - existing) > 1e-9 for existing in xs_sorted):
                    xs_sorted.append(x)
        xs_sorted.sort()
        if 1 < len(xs_sorted) <= 9:
            x_tick_values = xs_sorted
        else:
            _xl, _xh, x_tick_values = _nice_ticks(x_lo, x_hi, 6)
        x_ticks = [(sx(v), _fmt_tick(v, 0)) for v in x_tick_values if x_lo <= v <= x_hi]
        y_tick_pairs = [(sy(v), _fmt_tick(v, 0)) for v in y_ticks]

        self._paint_axes(painter, plot, x_ticks, y_tick_pairs, self._x_label, self._y_label)

        # Target line
        if self._target is not None:
            tv = _as_float(self._target.get("value"))
            if tv is not None:
                ty = sy(tv)
                tcolor = str(self._target.get("color", T.AMBER))
                pen = QPen(_qc(tcolor, 230), 1.6, Qt.DashLine)
                painter.setPen(pen)
                painter.drawLine(QPointF(plot.left(), ty), QPointF(plot.right(), ty))
                label = str(self._target.get("label", f"Target {_fmt_tick(tv, 0)}"))
                font = _font(9, bold=True)
                tw = _text_w(font, label) + 12
                lx = plot.right() - tw - 2
                baseline = ty - 5
                if baseline - 12 < plot.top() + 2:
                    baseline = ty + 15
                _draw_pill(painter, lx, baseline, label, tcolor, font, bg="#0f141d")

        # Series lines + markers
        for s in self._series:
            pts = s["points"]
            if not pts:
                continue
            color = s["color"]
            pen = QPen(_qc(color), 2.3)
            pen.setJoinStyle(Qt.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.NoBrush)
            poly = QPolygonF([QPointF(sx(x), sy(y)) for x, y in pts])
            painter.drawPolyline(poly)
            painter.setPen(Qt.NoPen)
            painter.setBrush(_qc(color))
            for x, y in pts:
                painter.drawEllipse(QPointF(sx(x), sy(y)), 3.6, 3.6)
            # highlight the final point value for quick reading
            lx, ly = pts[-1]
            val = f"{ly:.1f}%"
            font = _font(9, bold=True)
            tw = _text_w(font, val) + 10
            px = min(max(sx(lx) + 6, plot.left() + 2), plot.right() - tw - 2)
            py = max(plot.top() + 14, min(plot.bottom() - 4, sy(ly) - 6))
            _draw_pill(painter, px, py, val, color, font, bg="#0f141d")


# ---------------------------------------------------------------------------
# Grouped bar chart (per-modulation CRC, Top-1 vs Top-K)
# ---------------------------------------------------------------------------

class GroupedBarChart(_ChartBase):
    def __init__(self, title: str, subtitle: str = "", height: int = 330,
                 y_label: str = "Rate (%)", y_min: float = 0.0, y_max: float = 100.0,
                 target: Optional[Dict[str, Any]] = None, value_unit: str = "%",
                 parent: Optional[QWidget] = None):
        super().__init__(title, subtitle, height, parent)
        self._categories: List[str] = []
        self._series: List[Dict[str, Any]] = []
        self._target = target
        self._y_label = y_label
        self._y_min = y_min
        self._y_max = y_max
        self._value_unit = value_unit

    def set_data(self, categories: Sequence[str], series: Sequence[Dict[str, Any]],
                 target: Optional[Dict[str, Any]] = None, y_min: Optional[float] = None,
                 y_max: Optional[float] = None, y_label: Optional[str] = None) -> None:
        self._categories = [str(c) for c in categories]
        norm: List[Dict[str, Any]] = []
        for idx, item in enumerate(series or []):
            vals: List[Optional[float]] = []
            for v in item.get("values", []) or []:
                vals.append(_as_float(v))
            norm.append({
                "name": str(item.get("name", f"Series {idx + 1}")),
                "color": item.get("color") or T.SERIES_COLORS[idx % len(T.SERIES_COLORS)],
                "values": vals,
            })
        self._series = norm
        if target is not None:
            self._target = target
        if y_min is not None:
            self._y_min = y_min
        if y_max is not None:
            self._y_max = y_max
        if y_label is not None:
            self._y_label = y_label
        self.update()

    def set_target(self, target: Optional[Dict[str, Any]]) -> None:
        self._target = target
        self.update()

    def categories(self) -> List[str]:
        return self._categories

    def series(self) -> List[Dict[str, Any]]:
        return self._series

    def has_data(self) -> bool:
        return bool(self._categories) and any(
            any(v is not None for v in s["values"]) for s in self._series
        )

    def _paint_chart(self, painter: QPainter) -> None:
        legend = [(s["name"], s["color"], "box") for s in self._series]
        plot_top = self._paint_header(painter, legend, 0)

        # Dynamic bottom margin for possibly rotated category labels
        label_font = _font(9)
        max_label_w = max([_text_w(label_font, c) for c in self._categories] or [0])
        n = max(1, len(self._categories))
        approx_group_w = max(20.0, (self.width() - 62 - 18) / n)
        rotate = max_label_w > approx_group_w - 6
        bottom = 66 if rotate else 46
        plot = self._plot_rect(plot_top, left=62, right=18, bottom=bottom)

        vals = [v for s in self._series for v in s["values"] if v is not None]
        y_lo = self._y_min
        y_hi = self._y_max
        if vals:
            y_lo = min(y_lo, min(vals) - 2)
            y_hi = max(y_hi, max(vals) + 8)
        if self._target is not None:
            tv = _as_float(self._target.get("value"))
            if tv is not None:
                y_hi = max(y_hi, tv + 8)
        y_lo, y_hi, y_ticks = _nice_ticks(y_lo, y_hi, 5)

        def sy(v: float) -> float:
            return plot.bottom() - (v - y_lo) / (y_hi - y_lo) * plot.height()

        y_tick_pairs = [(sy(v), _fmt_tick(v, 0)) for v in y_ticks]
        group_w = plot.width() / n
        x_ticks = [(plot.left() + group_w * (i + 0.5), "") for i in range(n)]
        self._paint_axes(painter, plot, x_ticks, y_tick_pairs, "", self._y_label,
                         x_grid=False, y_grid=True)

        # Category labels (rotated when narrow)
        painter.setFont(label_font)
        for i, cat in enumerate(self._categories):
            cx = plot.left() + group_w * (i + 0.5)
            if rotate:
                painter.save()
                painter.translate(cx + 4, plot.bottom() + 10)
                painter.rotate(-32)
                painter.setPen(_qc(T.TEXT_SECONDARY))
                painter.drawText(QPointF(-_text_w(label_font, cat) / 2, 0), cat)
                painter.restore()
            else:
                painter.setPen(_qc(T.TEXT_SECONDARY))
                painter.drawText(QRectF(cx - group_w / 2, plot.bottom() + 5, group_w, 16),
                                 Qt.AlignHCenter | Qt.AlignTop, cat)

        # Target line
        if self._target is not None:
            tv = _as_float(self._target.get("value"))
            if tv is not None:
                ty = sy(tv)
                tcolor = str(self._target.get("color", T.AMBER))
                painter.setPen(QPen(_qc(tcolor, 230), 1.6, Qt.DashLine))
                painter.drawLine(QPointF(plot.left(), ty), QPointF(plot.right(), ty))
                label = str(self._target.get("label", f"Target {_fmt_tick(tv, 0)}"))
                font = _font(9, bold=True)
                tw = _text_w(font, label) + 12
                _draw_pill(painter, plot.right() - tw - 2, max(plot.top() + 14, ty - 5),
                           label, tcolor, font, bg="#0f141d")

        # Bars
        nser = max(1, len(self._series))
        group_inner = group_w * 0.72
        bar_gap = 2.0
        bar_w = max(3.0, min(30.0, (group_inner - bar_gap * (nser - 1)) / nser))
        total_w = bar_w * nser + bar_gap * (nser - 1)
        value_font = _font(8, bold=True)
        for i in range(n):
            gx = plot.left() + group_w * (i + 0.5) - total_w / 2
            for j, s in enumerate(self._series):
                v = s["values"][i] if i < len(s["values"]) else None
                if v is None:
                    continue
                bx = gx + j * (bar_w + bar_gap)
                by = sy(v)
                rect = QRectF(bx, by, bar_w, max(1.5, plot.bottom() - by))
                painter.setPen(Qt.NoPen)
                painter.setBrush(_qc(s["color"]))
                painter.drawRoundedRect(rect, 2, 2)
                if bar_w >= 15 and v > y_lo:
                    txt = (f"{v:.1f}{self._value_unit}" if bar_w >= 24 else f"{v:.0f}{self._value_unit}")
                    tw = _text_w(value_font, txt)
                    if tw <= bar_w + 10:
                        painter.setFont(value_font)
                        painter.setPen(_qc(T.TEXT))
                        painter.drawText(QRectF(bx - 5, by - 13, bar_w + 10, 12),
                                         Qt.AlignHCenter | Qt.AlignBottom, txt)


# ---------------------------------------------------------------------------
# Confusion matrix
# ---------------------------------------------------------------------------

class ConfusionMatrixChart(_ChartBase):
    def __init__(self, title: str = "Confusion Matrix", subtitle: str = "",
                 height: int = 430, parent: Optional[QWidget] = None):
        super().__init__(title, subtitle, height, parent)
        self._labels: List[str] = []
        self._matrix: List[List[float]] = []
        self._normalized: List[List[float]] = []
        self._no_data_text = "NO CONFUSION MATRIX — awaiting verified classification artifact"

    def set_data(self, labels: Sequence[str], matrix: Sequence[Sequence[Any]],
                 normalized: Optional[Sequence[Sequence[Any]]] = None) -> None:
        self._labels = [str(x) for x in labels]
        rows: List[List[float]] = []
        for row in matrix or []:
            rows.append([_as_float(v) or 0.0 for v in row])
        self._matrix = rows
        if normalized is not None:
            self._normalized = [[_as_float(v) or 0.0 for v in row] for row in normalized]
        else:
            self._normalized = []
            for row in rows:
                total = sum(row)
                self._normalized.append([(v / total) if total > 0 else 0.0 for v in row])
        n = len(self._labels)
        height = max(400, 150 + 36 * n)
        self._set_height(height)
        self.update()

    def has_data(self) -> bool:
        return bool(self._labels) and bool(self._matrix) and any(
            any(v != 0 for v in row) for row in self._matrix
        )

    def matrix(self) -> List[List[float]]:
        return self._matrix

    def _paint_chart(self, painter: QPainter) -> None:
        n = len(self._labels)
        if n == 0:
            self._paint_no_data(painter)
            return
        plot_top = self._paint_header(painter, [], 0)
        # margins for labels and a compact color scale
        left = 86 if n >= 6 else 70
        right = 64
        bottom = 76 if n >= 5 else 62
        plot = self._plot_rect(plot_top + 4, left=left, right=right, bottom=bottom)
        cell = min(plot.width() / n, plot.height() / n)
        grid_w = cell * n
        grid_h = cell * n
        ox = plot.left() + max(0.0, (plot.width() - grid_w) / 2)
        oy = plot.top() + max(0.0, (plot.height() - grid_h) / 2)

        max_count = max([max(row) for row in self._matrix] or [1.0]) or 1.0
        low = QColor("#101a28")
        high = QColor(T.CYAN)

        count_font = _font(10 if cell >= 36 else 9, bold=True)
        pct_font = _font(8)
        axis_font = _font(9)

        for r in range(n):
            for c in range(n):
                count = self._matrix[r][c] if r < len(self._matrix) and c < len(self._matrix[r]) else 0.0
                norm = 0.0
                if r < len(self._normalized) and c < len(self._normalized[r]):
                    norm = max(0.0, min(1.0, self._normalized[r][c]))
                # perceptual-ish blend using max count and row-normalized share
                strength = max(0.0, min(1.0, 0.55 * (count / max_count) + 0.45 * norm))
                col = QColor(
                    int(low.red() + (high.red() - low.red()) * strength),
                    int(low.green() + (high.green() - low.green()) * strength),
                    int(low.blue() + (high.blue() - low.blue()) * strength),
                )
                rect = QRectF(ox + c * cell + 1, oy + r * cell + 1, cell - 2, cell - 2)
                painter.setPen(QPen(_qc("#1b2739"), 1))
                painter.setBrush(col)
                painter.drawRoundedRect(rect, 2, 2)
                bright = strength > 0.55
                tc = QColor("#04131a") if bright else _qc(T.TEXT)
                painter.setPen(tc)
                painter.setFont(count_font)
                txt = f"{count:.0f}" if abs(count - round(count)) < 1e-6 else f"{count:.1f}"
                if cell >= 26:
                    painter.drawText(QRectF(rect.left(), rect.top() + (2 if cell >= 34 else 0), rect.width(),
                                            rect.height() * (0.6 if cell >= 32 else 1.0)),
                                     Qt.AlignCenter, txt)
                    if cell >= 32:
                        painter.setFont(pct_font)
                        painter.setPen(QColor("#0a2530") if bright else _qc(T.TEXT_SECONDARY))
                        painter.drawText(QRectF(rect.left(), rect.top() + rect.height() * 0.54,
                                                rect.width(), rect.height() * 0.4),
                                         Qt.AlignCenter, f"{norm * 100:.0f}%")
                else:
                    painter.drawText(rect, Qt.AlignCenter, txt)

        # y axis labels (reference)
        painter.setFont(axis_font)
        painter.setPen(_qc(T.TEXT_SECONDARY))
        for r, label in enumerate(self._labels):
            painter.drawText(QRectF(ox - (left - 10), oy + r * cell, left - 16, cell),
                             Qt.AlignRight | Qt.AlignVCenter, label)

        # x axis labels (predicted) rotated
        painter.setFont(axis_font)
        for c, label in enumerate(self._labels):
            painter.save()
            painter.translate(ox + c * cell + cell / 2 + 2, oy + grid_h + 8)
            painter.rotate(-32)
            painter.setPen(_qc(T.TEXT_SECONDARY))
            painter.drawText(QPointF(-_text_w(axis_font, label) / 2, 0), label)
            painter.restore()

        # axis titles
        title_font = _font(9, bold=True)
        painter.setFont(title_font)
        painter.setPen(_qc(T.TEXT_MUTED))
        painter.drawText(QRectF(ox, oy - 16, grid_w, 14), Qt.AlignHCenter | Qt.AlignBottom, "PREDICTED →")
        painter.save()
        painter.translate(ox - (left - 4), oy + grid_h / 2)
        painter.rotate(-90)
        painter.setFont(title_font)
        painter.setPen(_qc(T.TEXT_MUTED))
        painter.drawText(QRectF(-grid_h / 2, -10, grid_h, 14), Qt.AlignHCenter | Qt.AlignBottom, "REFERENCE →")
        painter.restore()

        # color scale
        bar_x = ox + grid_w + 14
        bar_w = 10
        bar_top = oy
        bar_h = min(grid_h, 150)
        steps = 24
        for s in range(steps):
            frac = 1.0 - s / (steps - 1)
            col = QColor(
                int(low.red() + (high.red() - low.red()) * frac),
                int(low.green() + (high.green() - low.green()) * frac),
                int(low.blue() + (high.blue() - low.blue()) * frac),
            )
            painter.setPen(Qt.NoPen)
            painter.setBrush(col)
            painter.drawRect(QRectF(bar_x, bar_top + s * bar_h / steps, bar_w, bar_h / steps + 1))
        painter.setPen(_qc(T.TEXT_SECONDARY))
        painter.setFont(_font(8))
        painter.drawText(QPointF(bar_x + bar_w + 4, bar_top + 8), f"{max_count:.0f}")
        painter.drawText(QPointF(bar_x + bar_w + 4, bar_top + bar_h), "0")
        painter.save()
        painter.translate(bar_x + bar_w + 34, bar_top + bar_h / 2)
        painter.rotate(-90)
        painter.setPen(_qc(T.TEXT_MUTED))
        painter.setFont(_font(8, bold=True))
        painter.drawText(QRectF(-bar_h / 2, -8, bar_h, 12), Qt.AlignCenter, "COUNT")
        painter.restore()


# ---------------------------------------------------------------------------
# R1 time-domain charts: waveform and power vs time
# ---------------------------------------------------------------------------

def _short_burst_label(burst: Dict[str, Any], index: int) -> str:
    bid = str(burst.get("burst_id") or burst.get("id") or f"B{index + 1}")
    # Compact identifiers such as "ota_433_b0001" -> "B1"
    tail = bid.rsplit("_b", 1)[-1] if "_b" in bid else bid
    if tail.isdigit():
        return f"B{int(tail)}"
    return f"B{index + 1}"


class _TimeSeriesChart(_ChartBase):
    """Shared time-axis/burst-overlay base for waveform and power plots."""

    def __init__(self, title: str, subtitle: str = "", height: int = 280,
                 y_label: str = "Amplitude", parent: Optional[QWidget] = None):
        super().__init__(title, subtitle, height, parent)
        self._times: List[float] = []
        self._values: List[float] = []
        self._bursts: List[Dict[str, Any]] = []
        self._selected: Optional[int] = None
        self._x_min: Optional[float] = None
        self._x_max: Optional[float] = None
        self._y_label = y_label

    def set_data(self, times_s: Sequence[Any], values: Sequence[Any],
                 bursts: Optional[Sequence[Dict[str, Any]]] = None,
                 selected_index: Optional[int] = None,
                 x_min: Optional[float] = None, x_max: Optional[float] = None) -> None:
        ts: List[float] = []
        vs: List[float] = []
        for t, v in zip(times_s or [], values or []):
            tf = _as_float(t)
            vf = _as_float(v)
            if tf is None or vf is None:
                continue
            ts.append(tf)
            vs.append(vf)
        # Keep arrays aligned; sort by time if needed
        if ts and any(ts[i] > ts[i + 1] for i in range(len(ts) - 1)):
            pairs = sorted(zip(ts, vs), key=lambda p: p[0])
            ts = [p[0] for p in pairs]
            vs = [p[1] for p in pairs]
        self._times = ts
        self._values = vs
        self._bursts = self._normalize_bursts(bursts)
        self._selected = selected_index
        self._x_min = x_min
        self._x_max = x_max
        self.update()

    def set_bursts(self, bursts: Optional[Sequence[Dict[str, Any]]], selected_index: Optional[int] = None) -> None:
        self._bursts = self._normalize_bursts(bursts)
        self._selected = selected_index
        self.update()

    def set_selected_burst(self, index: Optional[int]) -> None:
        self._selected = index
        self.update()

    def _normalize_bursts(self, bursts: Optional[Sequence[Dict[str, Any]]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for i, b in enumerate(bursts or []):
            if not isinstance(b, dict):
                continue
            start = _as_float(b.get("start_s", b.get("start_time_s")))
            end = _as_float(b.get("end_s", b.get("end_time_s")))
            if start is None:
                start = _as_float(b.get("start_ms"))
                start = start / 1000.0 if start is not None else None
            if end is None:
                end = _as_float(b.get("end_ms"))
                end = end / 1000.0 if end is not None else None
            if start is None or end is None or end <= start:
                continue
            out.append({
                "index": i,
                "burst_id": str(b.get("burst_id") or b.get("id") or f"B{i + 1}"),
                "start_s": start,
                "end_s": end,
            })
        return out

    def has_data(self) -> bool:
        return len(self._times) >= 2 and len(self._values) >= 2

    def _time_transform(self, span: float) -> Tuple[float, str]:
        if span <= 2.5:
            return 1000.0, "ms"
        return 1.0, "s"

    def _x_domain(self) -> Tuple[float, float, float, str]:
        t_lo = self._times[0] if self._times else 0.0
        t_hi = self._times[-1] if self._times else 1.0
        for b in self._bursts:
            t_lo = min(t_lo, b["start_s"])
            t_hi = max(t_hi, b["end_s"])
        if self._x_min is not None:
            t_lo = min(t_lo, self._x_min)
        if self._x_max is not None:
            t_hi = max(t_hi, self._x_max)
        if t_hi <= t_lo:
            t_hi = t_lo + 1.0
        span = t_hi - t_lo
        scale, unit = self._time_transform(span)
        pad = span * 0.015
        return (t_lo - pad) * scale, (t_hi + pad) * scale, scale, unit

    def _paint_burst_overlays(self, painter: QPainter, plot: QRectF, sx, y_lo: float, y_hi: float) -> None:
        for b in self._bursts:
            x1 = max(plot.left(), sx(b["start_s"]))
            x2 = min(plot.right(), sx(b["end_s"]))
            if x2 <= x1:
                continue
            selected = self._selected is not None and b["index"] == self._selected
            if selected:
                fill = _qc(T.GREEN, 42)
                border = _qc(T.GREEN, 210)
            else:
                fill = _qc(T.AMBER, 16)
                border = _qc(T.AMBER, 110)
            painter.setPen(Qt.NoPen)
            painter.setBrush(fill)
            painter.drawRect(QRectF(x1, plot.top(), x2 - x1, plot.height()))
            painter.setPen(QPen(border, 1.4 if selected else 1.0, Qt.SolidLine if selected else Qt.DashLine))
            painter.drawLine(QPointF(x1, plot.top()), QPointF(x1, plot.bottom()))
            painter.drawLine(QPointF(x2, plot.top()), QPointF(x2, plot.bottom()))
            label = _short_burst_label(b, b["index"])
            font = _font(8, bold=True)
            tw = _text_w(font, label)
            if x2 - x1 >= tw + 8:
                painter.setFont(font)
                painter.setPen(border)
                ly = plot.top() + 12
                if selected:
                    _draw_pill(painter, x1 + 3, ly, label, T.GREEN, font, bg="#0f141d")
                else:
                    painter.drawText(QPointF(x1 + 4, ly), label)

    def _paint_time_axes(self, painter: QPainter, plot: QRectF, x_lo_s: float, x_hi_s: float,
                         scale: float, unit: str, y_ticks: Sequence[Tuple[float, str]],
                         span_s: float) -> None:
        # x ticks at nice time steps
        span_units = (x_hi_s - x_lo_s) * scale
        _nlo, _nhi, raw_ticks = _nice_ticks(0.0, span_units, 6)
        step = raw_ticks[1] - raw_ticks[0] if len(raw_ticks) > 1 else 1.0
        decimals = _decimals_for(step)
        ticks = [v for v in raw_ticks if 0.0 <= v <= span_units + 1e-9]
        x_ticks = [(plot.left() + v / max(span_units, 1e-9) * plot.width(), _fmt_tick(v, decimals)) for v in ticks]
        self._paint_axes(painter, plot, x_ticks, y_ticks, f"Time ({unit})", self._y_label)


class WaveformChart(_TimeSeriesChart):
    """Raw IQ amplitude envelope with detected burst regions."""

    def __init__(self, title: str = "Raw Waveform (captured signal)", subtitle: str = "",
                 height: int = 280, parent: Optional[QWidget] = None):
        super().__init__(title, subtitle, height, y_label="Amplitude", parent=parent)
        self._no_data_text = "NO WAVEFORM DATA — select a capture and run R1 replay"
        self._unit = "normalized"

    def set_data(self, times_s: Sequence[Any], values: Sequence[Any],
                 bursts: Optional[Sequence[Dict[str, Any]]] = None,
                 selected_index: Optional[int] = None,
                 x_min: Optional[float] = None, x_max: Optional[float] = None,
                 unit: str = "normalized") -> None:
        self._unit = unit or "normalized"
        super().set_data(times_s, values, bursts, selected_index, x_min, x_max)

    def _paint_chart(self, painter: QPainter) -> None:
        legend = [("Waveform", T.CYAN, "line"), ("Burst regions", T.AMBER, "span")]
        if self._selected is not None:
            legend.append(("Selected burst", T.GREEN, "span"))
        plot_top = self._paint_header(painter, legend, 0)
        plot = self._plot_rect(plot_top)
        x_lo, x_hi, scale, unit = self._x_domain()
        span_s = (x_hi - x_lo) / scale

        def sx(t_s: float) -> float:
            return plot.left() + (t_s * scale - x_lo) / max(x_hi - x_lo, 1e-9) * plot.width()

        vals = self._values
        vmin = min(vals)
        vmax = max(vals)
        if vmax - vmin < 1e-9:
            vmax = vmin + 1.0
        pad = (vmax - vmin) * 0.08
        y_lo, y_hi, y_tick_vals = _nice_ticks(vmin - pad, vmax + pad, 4)

        def sy(v: float) -> float:
            return plot.bottom() - (v - y_lo) / (y_hi - y_lo) * plot.height()

        y_ticks = [(sy(v), _fmt_tick(v, 2 if abs(y_hi - y_lo) < 4 else 1)) for v in y_tick_vals]
        self._paint_time_axes(painter, plot, x_lo / scale, x_hi / scale, scale, unit, y_ticks, span_s)
        self._paint_burst_overlays(painter, plot, lambda t_s: sx(t_s), y_lo, y_hi)

        # Downsample into a min/max envelope when very dense so high-frequency
        # carriers remain visible and painting stays fast.
        n = len(self._times)
        target_cols = max(80, int(plot.width() * 1.4))
        pen = QPen(_qc(T.CYAN, 200), 1.1)
        painter.setPen(pen)
        if n <= target_cols * 2:
            poly = QPolygonF([QPointF(sx(t), sy(v)) for t, v in zip(self._times, self._values)])
            painter.drawPolyline(poly)
        else:
            bucket = max(1, n // target_cols)
            for start in range(0, n, bucket):
                seg_t = self._times[start:start + bucket]
                seg_v = self._values[start:start + bucket]
                if not seg_v:
                    continue
                tm = seg_t[len(seg_t) // 2]
                lo_v = min(seg_v)
                hi_v = max(seg_v)
                x = sx(tm)
                painter.drawLine(QPointF(x, sy(lo_v)), QPointF(x, sy(hi_v)))
        # subtle zero line
        if y_lo < 0 < y_hi:
            painter.setPen(QPen(_qc(T.BORDER), 1, Qt.DotLine))
            painter.drawLine(QPointF(plot.left(), sy(0.0)), QPointF(plot.right(), sy(0.0)))


class PowerChart(_TimeSeriesChart):
    """Power vs time trace with noise floor, detection threshold and burst overlays."""

    def __init__(self, title: str = "Power vs Time (detector view)", subtitle: str = "",
                 height: int = 280, parent: Optional[QWidget] = None):
        super().__init__(title, subtitle, height, y_label="Power (dBFS)", parent=parent)
        self._noise_floor: Optional[float] = None
        self._threshold: Optional[float] = None
        self._no_data_text = "NO POWER TRACE — select a capture and run R1 replay"

    def set_power_data(self, times_s: Sequence[Any], power_db: Sequence[Any],
                       noise_floor_db: Optional[float] = None,
                       threshold_db: Optional[float] = None,
                       bursts: Optional[Sequence[Dict[str, Any]]] = None,
                       selected_index: Optional[int] = None,
                       x_min: Optional[float] = None, x_max: Optional[float] = None) -> None:
        self._noise_floor = _as_float(noise_floor_db)
        self._threshold = _as_float(threshold_db)
        super().set_data(times_s, power_db, bursts, selected_index, x_min, x_max)

    def _paint_chart(self, painter: QPainter) -> None:
        legend = [("Power", T.CYAN, "line")]
        if self._noise_floor is not None:
            legend.append(("Noise floor", T.AMBER, "line"))
        if self._threshold is not None:
            legend.append(("Threshold", T.RED, "line"))
        if self._bursts:
            legend.append(("Burst regions", T.AMBER, "span"))
        plot_top = self._paint_header(painter, legend, 0)
        plot = self._plot_rect(plot_top)
        x_lo, x_hi, scale, unit = self._x_domain()
        span_s = (x_hi - x_lo) / scale

        def sx(t_s: float) -> float:
            return plot.left() + (t_s * scale - x_lo) / max(x_hi - x_lo, 1e-9) * plot.width()

        vals = list(self._values)
        if self._noise_floor is not None:
            vals.append(self._noise_floor)
        if self._threshold is not None:
            vals.append(self._threshold)
        vmin = min(vals)
        vmax = max(vals)
        if vmax - vmin < 1e-9:
            vmax = vmin + 1.0
        pad = (vmax - vmin) * 0.12
        y_lo, y_hi, y_tick_vals = _nice_ticks(vmin - pad, vmax + pad, 4)

        def sy(v: float) -> float:
            return plot.bottom() - (v - y_lo) / (y_hi - y_lo) * plot.height()

        y_ticks = [(sy(v), _fmt_tick(v, 0)) for v in y_tick_vals]
        self._paint_time_axes(painter, plot, x_lo / scale, x_hi / scale, scale, unit, y_ticks, span_s)
        self._paint_burst_overlays(painter, plot, lambda t_s: sx(t_s), y_lo, y_hi)

        # Noise floor / threshold lines
        line_font = _font(8, bold=True)
        if self._noise_floor is not None:
            ny = sy(self._noise_floor)
            painter.setPen(QPen(_qc(T.AMBER, 220), 1.4, Qt.DashLine))
            painter.drawLine(QPointF(plot.left(), ny), QPointF(plot.right(), ny))
            _draw_pill(painter, plot.left() + 6, max(plot.top() + 12, ny - 5),
                       f"Noise floor {self._noise_floor:.1f} dBFS", T.AMBER, line_font, bg="#0f141d")
        if self._threshold is not None:
            ty = sy(self._threshold)
            painter.setPen(QPen(_qc(T.RED, 220), 1.4, Qt.DashLine))
            painter.drawLine(QPointF(plot.left(), ty), QPointF(plot.right(), ty))
            label = f"Threshold {self._threshold:.1f} dBFS"
            tw = _text_w(line_font, label) + 12
            _draw_pill(painter, plot.right() - tw - 4, max(plot.top() + 12, ty - 5),
                       label, T.RED, line_font, bg="#0f141d")

        # Power trace (mean per bucket when dense)
        n = len(self._times)
        target_cols = max(80, int(plot.width() * 1.2))
        if n <= target_cols * 2:
            pts = [(t, v) for t, v in zip(self._times, self._values)]
        else:
            bucket = max(1, n // target_cols)
            pts = []
            for start in range(0, n, bucket):
                seg_t = self._times[start:start + bucket]
                seg_v = self._values[start:start + bucket]
                if not seg_v:
                    continue
                pts.append((seg_t[len(seg_t) // 2], sum(seg_v) / len(seg_v)))
        if len(pts) >= 2:
            painter.setPen(QPen(_qc(T.CYAN, 235), 1.7))
            painter.setBrush(Qt.NoBrush)
            painter.drawPolyline(QPolygonF([QPointF(sx(t), sy(v)) for t, v in pts]))
