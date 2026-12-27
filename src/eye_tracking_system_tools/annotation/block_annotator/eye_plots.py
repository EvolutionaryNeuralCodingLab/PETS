"""Live plots of both eyes around the current moment."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtWidgets

from eye_tracking_system_tools.annotation.block_annotator.eye_traces import (
    QUANTITIES,
    EyeTrace,
)

EYE_COLORS = {"left": "#1f77b4", "right": "#d62728"}
EYE_COLORS_ON_DARK = {"left": "#6cb6f0", "right": "#ff7b72"}
TITLES = {
    "horizontal": "Sideways (°)",
    "vertical": "Up-down (°)",
    "pupil": "Pupil diameter (px)",
}
# Where + points in the picture: in the video as recorded, and when it is mirrored.
DIRECTIONS = {"horizontal": ("right", "left"), "vertical": ("down", "up")}
# The smallest range shown: tracking noise in a still eye should look still.
MIN_SPAN = {"horizontal": 5.0, "vertical": 5.0, "pupil": 10.0}


def steady_range(low: float, high: float, min_span: float, current=None) -> tuple[float, float]:
    """A y range that holds the data and moves as little as possible while playing.

    ``current`` is kept as long as the data fit and fill at least a quarter of it.
    """
    span = max(high - low, min_span)
    if current is not None:
        a, b = current
        if a <= low and high <= b and (b - a) <= 4 * span:
            return current
    middle = 0.5 * (low + high)
    return middle - 0.65 * span, middle + 0.65 * span


class EyePlots(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._traces: dict[str, EyeTrace] = {}
        self._half_ms = 1000.0
        self._ms: float | None = None
        self._ranges: dict[str, tuple[float, float]] = {}
        self._mirrored: dict[str, dict[str, bool]] = {}
        self._sources = ""

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        palette = self.palette()
        ink = palette.color(palette.ColorRole.WindowText)
        self._ink = ink
        paper = palette.color(palette.ColorRole.Base)
        colors = EYE_COLORS_ON_DARK if paper.lightness() < 128 else EYE_COLORS
        self._legend = QtWidgets.QLabel(
            "Eyes around now: "
            f"<span style='color:{colors['left']}'>■</span> left  "
            f"<span style='color:{colors['right']}'>■</span> right"
        )
        layout.addWidget(self._legend)
        self._message = QtWidgets.QLabel()
        self._message.setWordWrap(True)
        self._message.hide()
        layout.addWidget(self._message)

        self._plots: dict[str, pg.PlotWidget] = {}
        self._curves: dict[tuple[str, str], pg.PlotDataItem] = {}
        for quantity in QUANTITIES:
            plot = pg.PlotWidget(background=paper)
            plot.setMinimumHeight(70)
            plot.setMenuEnabled(False)
            plot.setMouseEnabled(x=False, y=False)
            plot.hideButtons()
            plot.setTitle(TITLES[quantity], size="9pt", color=ink)
            for name in ("left", "bottom"):
                axis = plot.getAxis(name)
                axis.setPen(ink)
                axis.setTextPen(ink)
            plot.getAxis("left").setWidth(38)
            plot.addItem(pg.InfiniteLine(pos=0, angle=90, pen=pg.mkPen(ink, width=1)))
            for side, color in colors.items():
                self._curves[quantity, side] = plot.plot(
                    [], [], pen=pg.mkPen(color, width=1.5), connect="finite"
                )
            self._plots[quantity] = plot
            layout.addWidget(plot, stretch=1)
        self._apply_window()

    def set_traces(self, traces: dict[str, EyeTrace]) -> None:
        self._traces = dict(traces)
        self._ranges.clear()
        for quantity, plot in self._plots.items():
            plot.setVisible(any(quantity in t.values for t in traces.values()))
        have = {q for t in traces.values() for q in t.values}
        if not have:
            note = "No tracked eye data in this block yet."
        elif "horizontal" not in have:
            note = "No eye angles yet: they appear after the Kerr step in Preprocess."
        else:
            note = ""
        self._sources = "\n".join(f"{side} eye: {t.source}" for side, t in traces.items())
        self._message.setText(note)
        self._message.setVisible(bool(note))
        self._legend.setVisible(bool(have))
        self._show_directions()
        self._show_ms_axis_on_last()
        self.refresh()

    def set_mirrored(self, sideways: dict[str, bool], up_down: dict[str, bool]) -> None:
        """How each eye's video is mirrored on screen. The values never change; the titles say
        which way + points in the picture as it is shown."""
        self._mirrored = {"horizontal": dict(sideways), "vertical": dict(up_down)}
        self._show_directions()

    def _show_directions(self) -> None:
        for quantity, (plain, mirrored) in DIRECTIONS.items():
            on = self._mirrored.get(quantity, {})
            ways = {side: mirrored if on.get(side) else plain for side in EYE_COLORS}
            if len(set(ways.values())) == 1:
                text = f"+ is {ways['left']}"
            else:
                text = f"+ is {ways['left']} (left eye), {ways['right']} (right eye)"
            self._plots[quantity].setTitle(f"{TITLES[quantity]}: {text}", size="9pt", color=self._ink)
        self.setToolTip(
            "The titles say which way + points in the videos as they are shown now.\n" + self._sources
        )

    def set_half_window_ms(self, half_ms: float) -> None:
        self._half_ms = float(half_ms)
        self._ranges.clear()
        self._apply_window()
        self.refresh()

    def set_ms(self, ms: float) -> None:
        self._ms = float(ms)
        if self.isVisible():
            self.refresh()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self.refresh()

    def _apply_window(self) -> None:
        for plot in self._plots.values():
            plot.setXRange(-self._half_ms / 1000, self._half_ms / 1000, padding=0)

    def _show_ms_axis_on_last(self) -> None:
        shown = [p for p in self._plots.values() if not p.isHidden()]
        for plot in shown:
            plot.getAxis("bottom").setStyle(showValues=plot is shown[-1])
            plot.setLabel("bottom", "seconds from now" if plot is shown[-1] else None)

    def refresh(self) -> None:
        if self._ms is None:
            return
        for quantity, plot in self._plots.items():
            seen = []
            for side in EYE_COLORS:
                trace = self._traces.get(side)
                if trace is None or quantity not in trace.values:
                    self._curves[quantity, side].setData([], [])
                    continue
                t, y = trace.around(quantity, self._ms, self._half_ms)
                self._curves[quantity, side].setData(t / 1000, y)
                seen.append(y[np.isfinite(y)])
            seen = np.concatenate(seen) if seen else np.empty(0)
            if not seen.size:
                continue
            new = steady_range(
                float(seen.min()), float(seen.max()), MIN_SPAN[quantity], self._ranges.get(quantity)
            )
            if new != self._ranges.get(quantity):
                self._ranges[quantity] = new
                plot.setYRange(*new, padding=0)
