"""Event list, mark/edit/delete, range controls."""

from __future__ import annotations

import copy

from PyQt6 import QtCore, QtWidgets

from eye_tracking_system_tools.annotation.block_annotator.timefmt import format_time
from eye_tracking_system_tools.annotation.shared.models import (
    AnnotationEvent,
    BlockSession,
)


class AnnotationPanel(QtWidgets.QWidget):
    save_requested = QtCore.pyqtSignal()
    events_changed = QtCore.pyqtSignal()
    seek_requested = QtCore.pyqtSignal(float)
    entered = QtCore.pyqtSignal()  # Enter was pressed in a field

    def __init__(self, parent=None):
        super().__init__(parent)
        self._session: BlockSession | None = None
        self._events: list[AnnotationEvent] = []
        self._undo: list[list[AnnotationEvent]] = []
        self._current_index = 0

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        type_row = QtWidgets.QHBoxLayout()
        self._type_combo = QtWidgets.QComboBox()
        self._half_width = QtWidgets.QDoubleSpinBox()
        self._half_width.setRange(0.0, 60000.0)
        self._half_width.setValue(100.0)
        self._half_width.setDecimals(1)
        self._half_width.setPrefix("± ")
        self._half_width.setSuffix(" ms")
        self._half_width.setToolTip("How far a new event reaches before and after the moment you mark")
        type_row.addWidget(QtWidgets.QLabel("Type:"))
        type_row.addWidget(self._type_combo, stretch=1)
        type_row.addWidget(self._half_width)
        layout.addLayout(type_row)

        btn_row = QtWidgets.QGridLayout()
        self._btn_mark = QtWidgets.QPushButton("Mark event")
        self._btn_delete = QtWidgets.QPushButton("Delete")
        self._btn_undo = QtWidgets.QPushButton("Undo")
        self._btn_undo.setEnabled(False)
        self._btn_save = QtWidgets.QPushButton("Save now")
        self._btn_mark.setToolTip("Mark the current moment (M)")
        btn_row.addWidget(self._btn_mark, 0, 0)
        btn_row.addWidget(self._btn_undo, 0, 1)
        btn_row.addWidget(self._btn_delete, 1, 0)
        btn_row.addWidget(self._btn_save, 1, 1)
        layout.addLayout(btn_row)

        self._list = QtWidgets.QListWidget()
        layout.addWidget(self._list, stretch=1)

        edit = QtWidgets.QFormLayout()
        edit.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._edit_note = QtWidgets.QLineEdit()
        self._edit_start = QtWidgets.QDoubleSpinBox()
        self._edit_end = QtWidgets.QDoubleSpinBox()
        self._edit_start.setRange(-1e9, 1e9)
        self._edit_end.setRange(-1e9, 1e9)
        for w in (self._edit_start, self._edit_end):
            w.setDecimals(2)
            w.setSuffix(" ms")
        edit.addRow("Note:", self._edit_note)
        edit.addRow("Start:", self._edit_start)
        edit.addRow("End:", self._edit_end)
        layout.addLayout(edit)

        self._btn_mark.clicked.connect(self._mark_event)
        self._btn_delete.clicked.connect(self._delete_selected)
        self._btn_undo.clicked.connect(self.undo)
        self._btn_save.clicked.connect(self._emit_save)
        self._list.currentRowChanged.connect(self._on_row_changed)
        self._edit_note.editingFinished.connect(self._apply_edit_to_selected)
        self._edit_start.editingFinished.connect(self._apply_edit_to_selected)
        self._edit_end.editingFinished.connect(self._apply_edit_to_selected)
        for line in (
            self._edit_note,
            self._edit_start.lineEdit(),
            self._edit_end.lineEdit(),
            self._half_width.lineEdit(),
        ):
            line.returnPressed.connect(self.entered)

    def set_session(self, session: BlockSession, events: list[AnnotationEvent]) -> None:
        self._session = session
        self._events = list(events)
        self._undo.clear()
        self._btn_undo.setEnabled(False)
        self._edit_note.clear()
        self.reload_event_types(session.config.event_types)
        self._half_width.setValue(session.config.default_range_half_width_ms)
        self._refresh_list()

    def reload_event_types(
        self, event_types: list[str], *, select: str | None = None
    ) -> None:
        """Refresh the type dropdown; optionally select a type by name."""
        previous = select or self._type_combo.currentText()
        self._type_combo.blockSignals(True)
        self._type_combo.clear()
        for t in event_types:
            self._type_combo.addItem(t)
        if previous:
            idx = self._type_combo.findText(previous)
            if idx >= 0:
                self._type_combo.setCurrentIndex(idx)
        self._type_combo.blockSignals(False)

    def set_timeline_index(self, index: int) -> None:
        self._current_index = int(index)

    def events(self) -> list[AnnotationEvent]:
        return list(self._events)

    def _emit_save(self) -> None:
        self.commit_edit()
        self.save_requested.emit()

    def commit_edit(self) -> None:
        """Take in what is typed in the fields but not entered yet."""
        self._apply_edit_to_selected()

    def _before_change(self) -> None:
        self._undo.append(copy.deepcopy(self._events))
        del self._undo[:-100]
        self._btn_undo.setEnabled(True)

    def undo(self) -> None:
        """Take back the last mark, delete or edit."""
        if not self._undo:
            return
        row = self._list.currentRow()
        self._events = self._undo.pop()
        self._btn_undo.setEnabled(bool(self._undo))
        self._refresh_list()
        self._select(min(row, len(self._events) - 1))
        self.events_changed.emit()

    def _select(self, row: int) -> None:
        """Select a row and show it in the fields, without moving the video."""
        self._list.blockSignals(True)
        self._list.setCurrentRow(row)
        self._list.blockSignals(False)
        self._show_in_fields(row)

    def _show_in_fields(self, row: int) -> None:
        if not 0 <= row < len(self._events):
            self._edit_note.clear()
            return
        ev = self._events[row]
        self._edit_note.setText(ev.note)
        self._edit_start.setValue(ev.start_ms)
        self._edit_end.setValue(ev.end_ms)

    def _mark_event(self) -> None:
        if self._session is None:
            return
        self.commit_edit()
        hw = float(self._half_width.value())
        tp = self._session.ms_at(self._current_index)
        ev = AnnotationEvent(
            event_type=self._type_combo.currentText(),
            timepoint_ms=tp,
            start_ms=tp - hw,
            end_ms=tp + hw,
            range_half_width_ms=hw,
            row_index=self._current_index,
        )
        arena, le, re = self._session.frame_ids_at(self._current_index)
        ev.arena_frame = arena
        ev.l_eye_frame = le
        ev.r_eye_frame = re
        self._before_change()
        self._events.append(ev)
        self._refresh_list()
        self._list.setCurrentRow(len(self._events) - 1)
        self.events_changed.emit()

    def _delete_selected(self) -> None:
        row = self._list.currentRow()
        if 0 <= row < len(self._events):
            self._before_change()
            del self._events[row]
            self._refresh_list()
            self._select(min(row, len(self._events) - 1))
            self.events_changed.emit()

    def _on_row_changed(self, row: int) -> None:
        if row < 0 or row >= len(self._events):
            return
        self._show_in_fields(row)
        self.seek_requested.emit(self._events[row].timepoint_ms)

    def _apply_edit_to_selected(self) -> None:
        row = self._list.currentRow()
        if row < 0 or row >= len(self._events):
            return
        ev = self._events[row]
        note = self._edit_note.text()
        start, end = float(self._edit_start.value()), float(self._edit_end.value())
        # The fields show two decimals: compare at that precision, so that only looking at an
        # event never changes its times.
        new_start = abs(start - round(ev.start_ms, 2)) > 0.004
        new_end = abs(end - round(ev.end_ms, 2)) > 0.004
        if note == ev.note and not (new_start or new_end):
            return
        self._before_change()
        ev.note = note
        if new_start or new_end:
            width = ev.end_ms - ev.start_ms
            start = start if new_start else ev.start_ms
            end = end if new_end else ev.end_ms
            if end < start:  # one edge was moved past the other: move the whole event with it
                start, end = (start, start + width) if new_start else (end - width, end)
            ev.start_ms, ev.end_ms = start, end
            ev.timepoint_ms = 0.5 * (start + end)
            ev.range_half_width_ms = 0.5 * (end - start)
            self._follow_time(ev)
            self._select(row)
        self._list.item(row).setText(self._label(ev))
        self._list.item(row).setToolTip(self._tip(ev))
        self.events_changed.emit()

    def _follow_time(self, ev: AnnotationEvent) -> None:
        """Point the event's row and video frames at its time (Event Explorer reads by frame)."""
        ev.row_index = self._session.index_at_ms(ev.timepoint_ms)
        frames = (None, None, None)
        if ev.row_index is not None:
            frames = self._session.frame_ids_at(ev.row_index)
        ev.arena_frame, ev.l_eye_frame, ev.r_eye_frame = frames

    @staticmethod
    def _label(ev: AnnotationEvent) -> str:
        note = f"  ({ev.note})" if ev.note else ""
        return f"{format_time(ev.timepoint_ms, 2)}  {ev.event_type}{note}"

    @staticmethod
    def _tip(ev: AnnotationEvent) -> str:
        return (
            f"{ev.timepoint_ms:.1f} ms, from {ev.start_ms:.1f} to {ev.end_ms:.1f} "
            f"({ev.end_ms - ev.start_ms:.0f} ms long)"
        )

    def _refresh_list(self) -> None:
        self._list.blockSignals(True)
        self._list.clear()
        for ev in self._events:
            self._list.addItem(self._label(ev))
            self._list.item(self._list.count() - 1).setToolTip(self._tip(ev))
        self._list.blockSignals(False)
