"""The timeline: lanes with what happened in the block. Click to jump, drag to scrub."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from eye_tracking_system_tools.annotation.block_annotator.timefmt import format_time

GUTTER = 172  # room for the lane names
RULER = 18
LANE = 17
MIN_VIEW_MS = 500.0
TICKS_S = (0.1, 0.2, 0.5, 1, 2, 5, 10, 30, 60, 120, 300, 600, 1800, 3600)


@dataclass(frozen=True)
class Mark:
    start_ms: float
    end_ms: float
    color: str
    tip: str = ""
    id: object = None  # given back by ``mark_clicked``; None = only shown
    hollow: bool = False  # not decided yet


@dataclass
class Lane:
    name: str
    marks: list[Mark] = field(default_factory=list)
    curve: tuple[np.ndarray, np.ndarray] | None = None  # bin edges (ms), heights
    color: str = "#888888"
    tip: str = ""


class Timeline(QtWidgets.QWidget):
    seek = QtCore.pyqtSignal(float)
    mark_clicked = QtCore.pyqtSignal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._range = (0.0, 1.0)
        self._view = (0.0, 1.0)
        self._ms = 0.0
        self._lanes: list[Lane] = []
        self._note = ""
        self._selected: object = None
        self._picture: QtGui.QPixmap | None = None
        self._scrubbing = False
        self.setMouseTracking(True)
        self.setSizePolicy(
            QtWidgets.QSizePolicy.Policy.Expanding, QtWidgets.QSizePolicy.Policy.Fixed
        )
        self._fit_height()

    # ------------------------------------------------------------ what is shown
    def set_range(self, start_ms: float, end_ms: float) -> None:
        self._range = (float(start_ms), max(float(end_ms), float(start_ms) + 1.0))
        self.show_all()

    def set_lanes(self, lanes: list[Lane], note: str = "") -> None:
        self._lanes = list(lanes)
        self._note = note
        self._fit_height()
        self._redraw()

    def set_selected(self, mark_id: object) -> None:
        if mark_id != self._selected:
            self._selected = mark_id
            self._redraw()

    def set_ms(self, ms: float) -> None:
        old, self._ms = self._ms, float(ms)
        a, b = self._view
        if self._scrubbing or a <= ms <= b:
            for at in (old, self._ms):
                self.update(int(self.x_of(at)) - 3, 0, 7, self.height())
            return
        # The moment left the part that is shown: follow it, a page at a time.
        width = b - a
        self._set_view(ms - (0.1 if ms > b else 0.9) * width, width)

    def show_all(self) -> None:
        self._view = self._range
        self._redraw()

    @property
    def view(self) -> tuple[float, float]:
        return self._view

    @property
    def zoomed(self) -> bool:
        return self._view != self._range

    def zoom(self, factor: float, around_ms: float) -> None:
        """``factor`` below 1 shows less time, more closely."""
        a, b = self._view
        whole = self._range[1] - self._range[0]
        width = min(max((b - a) * factor, min(MIN_VIEW_MS, whole)), whole)
        self._set_view(around_ms - (around_ms - a) / (b - a) * width, width)

    def pan(self, ms: float) -> None:
        a, b = self._view
        self._set_view(a + ms, b - a)

    def _set_view(self, start: float, width: float) -> None:
        lo, hi = self._range
        width = min(width, hi - lo)
        start = min(max(start, lo), hi - width)
        self._view = self._range if width >= hi - lo else (start, start + width)
        self._redraw()

    # ------------------------------------------------------------ places
    def _track(self) -> tuple[float, float]:
        return float(GUTTER), float(max(GUTTER + 10, self.width() - 6))

    def x_of(self, ms):
        left, right = self._track()
        a, b = self._view
        return left + (ms - a) / (b - a) * (right - left)

    def ms_of(self, x: float) -> float:
        left, right = self._track()
        a, b = self._view
        ms = a + (x - left) / (right - left) * (b - a)
        return min(max(ms, self._range[0]), self._range[1])

    def _lane_top(self, i: int) -> int:
        return RULER + i * LANE

    def _fit_height(self) -> None:
        lines = max(1, len(self._lanes))
        note = self.fontMetrics().height() + 2 if self._note else 0
        self.setFixedHeight(RULER + lines * LANE + 4 + note)

    def mark_at(self, pos: QtCore.QPointF) -> Mark | None:
        """The shortest mark under the mouse, so a short one inside a long one can be reached."""
        i = int((pos.y() - RULER) // LANE)
        if pos.y() < RULER or not 0 <= i < len(self._lanes) or pos.x() < GUTTER:
            return None
        near = [
            m for m in self._lanes[i].marks
            if self.x_of(m.start_ms) - 3 <= pos.x() <= max(self.x_of(m.end_ms), self.x_of(m.start_ms) + 3) + 3
        ]
        return min(
            near,
            key=lambda m: (m.end_ms - m.start_ms, abs(self.x_of(0.5 * (m.start_ms + m.end_ms)) - pos.x())),
            default=None,
        )

    # ------------------------------------------------------------ drawing
    def _redraw(self) -> None:
        self._picture = None
        self.update()

    def resizeEvent(self, event) -> None:
        self._picture = None
        super().resizeEvent(event)

    def changeEvent(self, event) -> None:
        if event.type() == QtCore.QEvent.Type.PaletteChange:
            self._redraw()
        super().changeEvent(event)

    def paintEvent(self, event) -> None:
        ratio = self.devicePixelRatioF()
        if self._picture is None or self._picture.devicePixelRatio() != ratio:
            self._picture = self._draw(ratio)
        p = QtGui.QPainter(self)
        p.drawPixmap(0, 0, self._picture)
        a, b = self._view
        if a <= self._ms <= b:
            x = self.x_of(self._ms)
            bottom = RULER + max(1, len(self._lanes)) * LANE + 2
            p.setPen(QtGui.QPen(self.palette().color(QtGui.QPalette.ColorRole.WindowText), 1.5))
            p.drawLine(QtCore.QPointF(x, 2), QtCore.QPointF(x, bottom))

    def _draw(self, ratio: float) -> QtGui.QPixmap:
        pix = QtGui.QPixmap(self.size() * ratio)
        pix.setDevicePixelRatio(ratio)
        role = QtGui.QPalette.ColorRole
        ink, base = self.palette().color(role.WindowText), self.palette().color(role.Base)
        soft = QtGui.QColor(ink)
        soft.setAlpha(45)
        pix.fill(self.palette().color(role.Window))
        p = QtGui.QPainter(pix)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        left, right = self._track()
        lanes_bottom = RULER + max(1, len(self._lanes)) * LANE
        p.fillRect(QtCore.QRectF(left, RULER, right - left, lanes_bottom - RULER), base)
        font = p.font()
        font.setPointSizeF(max(8.0, font.pointSizeF() - 2))
        p.setFont(font)
        self._draw_ruler(p, ink, soft, lanes_bottom)
        if self.zoomed:
            link = self.palette().color(role.Link)
            p.setPen(link)
            p.drawText(QtCore.QRectF(0, 0, GUTTER - 8, RULER),
                       int(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter),
                       "Show whole block")
        for i, lane in enumerate(self._lanes):
            top = self._lane_top(i)
            p.setPen(ink)
            p.drawText(QtCore.QRectF(0, top, GUTTER - 8, LANE),
                       int(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter),
                       lane.name)
            p.setPen(QtGui.QPen(soft, 1))
            p.drawLine(QtCore.QPointF(left, top + LANE), QtCore.QPointF(right, top + LANE))
            p.save()
            p.setClipRect(QtCore.QRectF(left, top, right - left, LANE))
            if lane.curve is not None:
                self._draw_curve(p, lane, top)
            for mark in lane.marks:
                self._draw_mark(p, mark, top, ink)
            p.restore()
        if self._note:
            soft.setAlpha(170)
            p.setPen(soft)
            box = QtCore.QRectF(left, lanes_bottom + 3, right - left, self.height() - lanes_bottom - 3)
            text = p.fontMetrics().elidedText(
                self._note, QtCore.Qt.TextElideMode.ElideRight, int(box.width()))
            p.drawText(box, int(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop), text)
        p.end()
        return pix

    def _draw_ruler(self, p, ink, soft, bottom) -> None:
        a, b = self._view
        left, right = self._track()
        room = (right - left) / 70  # labels that fit
        step = next((t for t in TICKS_S if (b - a) / 1000 / t <= room), TICKS_S[-1]) * 1000
        for k in range(int(np.ceil(a / step)), int(b // step) + 1):
            x = self.x_of(k * step)
            p.setPen(QtGui.QPen(soft, 1))
            p.drawLine(QtCore.QPointF(x, RULER - 4), QtCore.QPointF(x, bottom))
            if x + 40 < right:
                p.setPen(ink)
                p.drawText(QtCore.QPointF(x + 3, RULER - 5), format_time(k * step, 1 if step < 1000 else 0))

    def _draw_mark(self, p, mark: Mark, top: float, ink) -> None:
        a, b = self._view
        if mark.end_ms < a or mark.start_ms > b:
            return
        x0, x1 = self.x_of(mark.start_ms), self.x_of(mark.end_ms)
        if x1 - x0 < 3:  # still visible with the whole block on screen
            x0, x1 = 0.5 * (x0 + x1) - 1.5, 0.5 * (x0 + x1) + 1.5
        box = QtCore.QRectF(x0, top + 3, x1 - x0, LANE - 5)
        color = QtGui.QColor(mark.color)
        if mark.hollow:
            fill = QtGui.QColor(color)
            fill.setAlpha(70)
            p.fillRect(box, fill)
            p.setPen(QtGui.QPen(color, 1))
            p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            p.drawRect(box)
        else:
            p.fillRect(box, color)
        if mark.id is not None and mark.id == self._selected:
            p.setPen(QtGui.QPen(ink, 2))
            p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
            p.drawRect(box.adjusted(-2, -2, 2, 2))

    def _draw_curve(self, p, lane: Lane, top: float) -> None:
        edges, heights = lane.curve
        highest = float(np.max(heights)) if len(heights) else 0.0
        if highest <= 0:
            return
        color = QtGui.QColor(lane.color)
        for a, b, h in zip(edges[:-1], edges[1:], heights):
            if b < self._view[0] or a > self._view[1] or h <= 0:
                continue
            tall = (LANE - 3) * h / highest
            x0 = self.x_of(a)
            p.fillRect(QtCore.QRectF(x0, top + LANE - tall, max(1.0, self.x_of(b) - x0), tall), color)

    # ------------------------------------------------------------ mouse
    def mousePressEvent(self, event) -> None:
        if event.button() != QtCore.Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        pos = event.position()
        if pos.x() < GUTTER:
            if pos.y() < RULER and self.zoomed:
                self.show_all()
            return
        mark = self.mark_at(pos)
        if mark is not None and mark.id is not None:
            self.mark_clicked.emit(mark.id)
            return
        self._scrubbing = True
        # On something short: exactly its start, not a pixel beside it.
        short = mark is not None and self.x_of(mark.end_ms) - self.x_of(mark.start_ms) < 12
        self.seek.emit(mark.start_ms if short else self.ms_of(pos.x()))

    def mouseMoveEvent(self, event) -> None:
        if self._scrubbing:
            self.seek.emit(self.ms_of(event.position().x()))

    def mouseReleaseEvent(self, event) -> None:
        self._scrubbing = False
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event) -> None:
        self.mousePressEvent(event)

    def wheelEvent(self, event) -> None:
        delta = event.pixelDelta() if not event.pixelDelta().isNull() else event.angleDelta() / 2
        if abs(delta.x()) > abs(delta.y()):
            a, b = self._view
            left, right = self._track()
            self.pan(-delta.x() * (b - a) / (right - left))
        elif delta.y():
            self.zoom(float(0.995 ** delta.y()), self.ms_of(max(event.position().x(), GUTTER)))
        event.accept()

    def event(self, event) -> bool:
        if event.type() == QtCore.QEvent.Type.ToolTip:
            pos = QtCore.QPointF(event.pos())
            mark = self.mark_at(pos)
            i = int((pos.y() - RULER) // LANE)
            if mark is not None:
                text = mark.tip
            elif pos.y() >= RULER and 0 <= i < len(self._lanes):
                text = self._lanes[i].tip
            elif self._note and pos.y() > RULER + max(1, len(self._lanes)) * LANE:
                text = self._note
            else:
                text = "Click to jump, drag to scrub, scroll to zoom, scroll sideways to move along."
            QtWidgets.QToolTip.showText(event.globalPos(), text, self)
            return True
        return super().event(event)
