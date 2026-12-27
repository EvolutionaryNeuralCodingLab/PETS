"""The events of the block and the suggestions: mark, correct, retype, accept, reject."""

from __future__ import annotations

import copy
from datetime import datetime, timezone

from PyQt6 import QtCore, QtGui, QtWidgets

from eye_tracking_system_tools.annotation.block_annotator.detect import Suggestion, still_open
from eye_tracking_system_tools.annotation.block_annotator.lanes import type_color
from eye_tracking_system_tools.annotation.block_annotator.timefmt import format_time
from eye_tracking_system_tools.annotation.shared.models import (
    BY_HAND,
    AnnotationEvent,
    BlockSession,
)

EVENTS_AND_OPEN, EVENTS, OPEN, REJECTED = "Events and to review", "Events", "To review", "Rejected"
ALL_TYPES, ALL_SOURCES, NO_TYPE = "All types", "All sources", "(no type yet)"
MAX_KEYS = 9

ItemId = tuple[str, str]  # ("event", event id) or ("suggestion", its key)


class AnnotationPanel(QtWidgets.QWidget):
    save_requested = QtCore.pyqtSignal()
    events_changed = QtCore.pyqtSignal()
    seek_requested = QtCore.pyqtSignal(float)
    entered = QtCore.pyqtSignal()  # Enter was pressed in a field
    items_changed = QtCore.pyqtSignal()  # what the list and the timeline show
    selected_changed = QtCore.pyqtSignal(object)
    said = QtCore.pyqtSignal(str)  # one line for the user

    def __init__(self, parent=None):
        super().__init__(parent)
        self._session: BlockSession | None = None
        self._events: list[AnnotationEvent] = []
        self._found: list[Suggestion] = []  # by the detectors, with the present settings
        self._kept: dict[str, Suggestion] = {}  # rejected, or moved and not decided yet
        self._undo: list[tuple[list[AnnotationEvent], dict[str, Suggestion]]] = []
        self._types: list[str] = []
        self._current_index = 0
        self._selected: ItemId | None = None
        self._ids: list[ItemId] = []  # of the rows in the list
        self._waiting: str | None = None  # "retype" or "accept": the next number is a type

        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        type_row = QtWidgets.QHBoxLayout()
        self._type_combo = QtWidgets.QComboBox()
        self._type_combo.setToolTip("Press the number of a type to mark it at the current moment")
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

        def button(text, tip, row, column):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.setMinimumWidth(40)
            grid.addWidget(b, row, column * width, 1, width)
            return b

        grid = QtWidgets.QGridLayout()
        width = 2  # three buttons in the first row, two in the second
        self._btn_mark = button("Mark (M)", "Mark the current moment. Or press the number of a type", 0, 0)
        self._btn_undo = button("Undo", "Take back the last change or decision", 0, 1)
        self._btn_delete = button("Delete", "Delete the selected event", 0, 2)
        self._btn_undo.setEnabled(False)
        width = 3
        self._btn_accept = button("Accept (A)", "Keep the selected suggestion as an event", 1, 0)
        self._btn_reject = button("Reject (X)", "The selected suggestion is not an event", 1, 1)
        layout.addLayout(grid)

        filters = QtWidgets.QHBoxLayout()
        self._show = QtWidgets.QComboBox()
        self._show.addItems([EVENTS_AND_OPEN, EVENTS, OPEN, REJECTED])
        self._show_type = QtWidgets.QComboBox()
        self._show_type.addItem(ALL_TYPES)
        self._show_source = QtWidgets.QComboBox()
        self._show_source.addItem(ALL_SOURCES)
        for combo in (self._show, self._show_type, self._show_source):
            combo.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed
            )
            combo.setToolTip("What the list below shows")
            combo.currentIndexChanged.connect(self._refresh_list)
            filters.addWidget(combo, stretch=1)
        layout.addLayout(filters)
        self._count = QtWidgets.QLabel("")
        layout.addWidget(self._count)

        self._list = QtWidgets.QListWidget()
        self._list.setMinimumHeight(130)
        self._list.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._list.setIconSize(QtCore.QSize(12, 12))
        layout.addWidget(self._list, stretch=1)

        edit = QtWidgets.QFormLayout()
        edit.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        self._edit_note = QtWidgets.QLineEdit()
        self._edit_start = QtWidgets.QDoubleSpinBox()
        self._edit_end = QtWidgets.QDoubleSpinBox()
        for w, tip in ((self._edit_start, "I sets it to the current moment"),
                       (self._edit_end, "O sets it to the current moment")):
            w.setRange(-1e9, 1e9)
            w.setDecimals(2)
            w.setSuffix(" ms")
            w.setToolTip(tip)
            w.setButtonSymbols(QtWidgets.QAbstractSpinBox.ButtonSymbols.NoButtons)
            w.setMinimumWidth(60)
        times = QtWidgets.QHBoxLayout()
        times.addWidget(self._edit_start, stretch=1)
        times.addWidget(QtWidgets.QLabel("to"))
        times.addWidget(self._edit_end, stretch=1)
        edit.addRow("Note:", self._edit_note)
        edit.addRow("From:", times)
        layout.addLayout(edit)

        self._btn_mark.clicked.connect(self._mark_event)
        self._btn_delete.clicked.connect(self._delete_selected)
        self._btn_undo.clicked.connect(self.undo)
        self._btn_accept.clicked.connect(self.accept)
        self._btn_reject.clicked.connect(self.reject)
        self._list.currentRowChanged.connect(self._on_row_changed)
        self._list.itemClicked.connect(lambda item: self._on_row_changed(self._list.row(item)))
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
        self._update_buttons()

    # ------------------------------------------------------------ what is loaded
    def set_session(
        self, session: BlockSession, events: list[AnnotationEvent], kept: list[Suggestion] = ()
    ) -> None:
        self._session = session
        self._events = list(events)
        self._kept = {s.key: s for s in kept}
        self._found = []
        self._undo.clear()
        self._btn_undo.setEnabled(False)
        self._waiting = None
        self._edit_note.clear()
        self.reload_event_types(session.config.event_types)
        self._half_width.setValue(session.config.default_range_half_width_ms)
        self._selected = None
        self.selected_changed.emit(None)
        self._refresh_list()

    def set_found(self, found: list[Suggestion]) -> None:
        """New suggestions from the detectors. What was decided before stays decided."""
        self._found = list(found)
        self._refresh_list()

    def reload_event_types(self, event_types: list[str], *, select: str | None = None) -> None:
        """Refresh the type dropdown; optionally select a type by name."""
        self._types = list(event_types)
        previous = select or self.current_type()
        self._type_combo.blockSignals(True)
        self._type_combo.clear()
        for i, t in enumerate(event_types):
            self._type_combo.addItem(f"{i + 1}  {t}" if i < MAX_KEYS else t, t)
            self._type_combo.setItemIcon(i, _swatch(type_color(t, event_types)))
        self._type_combo.setCurrentIndex(max(0, self._type_combo.findData(previous)))
        self._type_combo.blockSignals(False)

    def set_half_width(self, half_ms: float) -> None:
        self._half_width.setValue(half_ms)

    def refresh(self) -> None:
        self._refresh_list()

    def current_type(self) -> str:
        return self._type_combo.currentData() or ""

    def set_timeline_index(self, index: int) -> None:
        self._current_index = int(index)

    def events(self) -> list[AnnotationEvent]:
        return list(self._events)

    def event_types_used(self) -> set[str]:
        return {e.event_type for e in self._events}

    def record(self) -> dict | None:
        """The suggestions' file: what was decided and what is still open. None = nothing to keep."""
        accepted = [e for e in self._events if e.detector]
        if not self._kept and not accepted:
            return None
        return {
            "kept": [s.to_dict() for s in self._kept.values()],
            "accepted": [{"event_id": e.id, **e.detector} for e in accepted],
            "to_review": [s.to_dict() for s in self.open_suggestions()],
        }

    def open_suggestions(self) -> list[Suggestion]:
        moved = [s for s in self._kept.values() if s.status == "open"]
        decided = [(s.detector, *s.as_found[1:]) for s in self._kept.values()]
        decided += [
            (e.detector["name"], *e.detector["found"][1:]) for e in self._events if e.detector
        ]
        marked = [(e.event_type.lower(), e.timepoint_ms) for e in self._events if not e.detector]

        def by_hand_already(s: Suggestion) -> bool:
            return any(t == s.event_type.lower() and s.start_ms <= ms <= s.end_ms for t, ms in marked)

        return moved + [s for s in still_open(self._found, decided) if not by_hand_already(s)]

    # ------------------------------------------------------------ the list
    def _items(self, *, filtered: bool = True) -> list[tuple[ItemId, AnnotationEvent | Suggestion]]:
        show = self._show.currentText() if filtered else EVENTS_AND_OPEN
        items: list = []
        if show in (EVENTS_AND_OPEN, EVENTS):
            items += [(("event", e.id), e) for e in self._events]
        if show in (EVENTS_AND_OPEN, OPEN):
            items += [(("suggestion", s.key), s) for s in self.open_suggestions()]
        if show == REJECTED:
            items += [(("suggestion", k), s) for k, s in self._kept.items() if s.status == "rejected"]
        if filtered:
            kind, source = self._show_type.currentText(), self._show_source.currentText()
            if kind != ALL_TYPES:
                items = [i for i in items if (i[1].event_type or NO_TYPE) == kind]
            if source != ALL_SOURCES:
                items = [i for i in items if _source(i[1]) == source]
        return sorted(items, key=lambda i: i[1].timepoint_ms)

    def shown_items(self) -> list[tuple[ItemId, AnnotationEvent | Suggestion]]:
        """What the list shows, in order of time."""
        return self._items()

    def _refresh_list(self) -> None:
        self._refresh_filters()
        items = self._items()
        self._ids = [i for i, _ in items]
        self._list.blockSignals(True)
        self._list.clear()
        for _, thing in items:
            row = QtWidgets.QListWidgetItem(
                _swatch(type_color(thing.event_type, self._types), isinstance(thing, Suggestion)),
                self._label(thing),
            )
            row.setToolTip(self._tip(thing))
            self._list.addItem(row)
        if self._selected in self._ids:
            self._list.setCurrentRow(self._ids.index(self._selected))
        self._list.blockSignals(False)
        if self._selected is not None and self._get(self._selected) is None:
            self._set_selected(None)
        waiting = len(self.open_suggestions())
        rejected = sum(s.status == "rejected" for s in self._kept.values())
        text = f"{len(self._events)} event{'s' if len(self._events) != 1 else ''}"
        if self._found or self._kept:
            text += f", {waiting} to review" + (f", {rejected} rejected" if rejected else "")
        self._count.setText(text)
        self._update_buttons()
        self.items_changed.emit()

    def _refresh_filters(self) -> None:
        things = [t for _, t in self._items(filtered=False)] + list(self._kept.values())
        types = self._types + sorted({t.event_type or NO_TYPE for t in things} - set(self._types))
        for combo, first, names in (
            (self._show_type, ALL_TYPES, types),
            (self._show_source, ALL_SOURCES, sorted({_source(t) for t in things})),
        ):
            now = combo.currentText()
            if [combo.itemText(i) for i in range(1, combo.count())] == names:
                continue
            combo.blockSignals(True)
            combo.clear()
            combo.addItems([first, *names])
            combo.setCurrentIndex(max(0, combo.findText(now)))
            combo.blockSignals(False)

    def _show_everything(self) -> None:
        for combo in (self._show, self._show_type, self._show_source):
            combo.blockSignals(True)
            combo.setCurrentIndex(0)
            combo.blockSignals(False)
        self._refresh_list()

    @staticmethod
    def _label(thing) -> str:
        note = f"  ({thing.note})" if thing.note else ""
        kind = thing.event_type
        if isinstance(thing, Suggestion):
            kind = kind or thing.detector.capitalize()
            kind += "?" if thing.status == "open" else " (rejected)"
        return f"{format_time(thing.timepoint_ms, 2)}  {kind}{note}"

    @staticmethod
    def _tip(thing) -> str:
        return (
            f"{thing.timepoint_ms:.1f} ms, from {thing.start_ms:.1f} to {thing.end_ms:.1f} "
            f"({thing.end_ms - thing.start_ms:.0f} ms long)\nFrom: {_source(thing)}"
        )

    # ------------------------------------------------------------ selecting
    def _get(self, item: ItemId | None) -> AnnotationEvent | Suggestion | None:
        if item is None:
            return None
        kind, key = item
        if kind == "event":
            return next((e for e in self._events if e.id == key), None)
        if key in self._kept:
            return self._kept[key]
        return next((s for s in self.open_suggestions() if s.key == key), None)

    def selected(self) -> AnnotationEvent | Suggestion | None:
        return self._get(self._selected)

    def _set_selected(self, item: ItemId | None) -> None:
        self._selected = item
        self.stop_waiting()
        self._show_in_fields()
        self._update_buttons()
        self.selected_changed.emit(item)

    def select(self, item: ItemId, *, seek: bool = True) -> bool:
        """Select an event or suggestion, showing it in the list even if a filter hid it."""
        if self._selected != item:
            self.commit_edit()
        thing = self._get(item)
        if thing is None:
            return False
        if item not in self._ids:
            self._show_everything()
        if item not in self._ids:
            return False
        self._list.blockSignals(True)
        self._list.setCurrentRow(self._ids.index(item))
        self._list.blockSignals(False)
        self._set_selected(item)
        if seek:
            self.seek_requested.emit(thing.timepoint_ms)
        return True

    def _on_row_changed(self, row: int) -> None:
        if 0 <= row < len(self._ids):
            self._set_selected(self._ids[row])
            self.seek_requested.emit(self.selected().timepoint_ms)

    def go(self, step: int) -> None:
        """To the next (+1) or previous (-1) one in the list, counted from the current moment."""
        if self._session is None:
            return
        self.commit_edit()
        items = self._items()
        now = self._session.ms_at(self._current_index)
        here = self.selected()
        if here is not None and self._selected in self._ids and self._is_at(here, now):
            row = self._ids.index(self._selected) + step
        elif step > 0:
            row = next((i for i, (_, t) in enumerate(items) if t.timepoint_ms > now), len(items))
        else:
            row = len([1 for _, t in items if t.timepoint_ms < now]) - 1
        if 0 <= row < len(items):
            self.select(items[row][0])
        else:
            self.said.emit("Nothing further " + ("ahead." if step > 0 else "back."))

    def _is_at(self, thing, now: float) -> bool:
        at = self._session.index_at_ms(thing.timepoint_ms)
        return at is not None and abs(at - self._current_index) <= 1 or thing.timepoint_ms == now

    def _show_in_fields(self) -> None:
        thing = self.selected()
        self._edit_note.setText(thing.note if thing else "")
        for spin, value in ((self._edit_start, thing and thing.start_ms),
                            (self._edit_end, thing and thing.end_ms)):
            spin.setEnabled(thing is not None)
            spin.setValue(value or 0.0)
        self._edit_note.setEnabled(thing is not None)

    def _update_buttons(self) -> None:
        thing = self.selected()
        suggestion = isinstance(thing, Suggestion)
        self._btn_accept.setEnabled(suggestion)
        self._btn_reject.setEnabled(suggestion and thing.status == "open")
        self._btn_delete.setEnabled(isinstance(thing, AnnotationEvent))

    # ------------------------------------------------------------ changes
    def save_now(self) -> None:
        self.commit_edit()
        self.save_requested.emit()

    def commit_edit(self) -> None:
        """Take in what is typed in the fields but not entered yet."""
        self._apply_edit_to_selected()

    def _before_change(self) -> None:
        self._undo.append((copy.deepcopy(self._events), dict(self._kept)))
        del self._undo[:-100]
        self._btn_undo.setEnabled(True)

    def _after_change(self) -> None:
        self._refresh_list()
        self._show_in_fields()
        self.events_changed.emit()

    def undo(self) -> None:
        """Take back the last mark, delete, edit or decision."""
        if not self._undo:
            return
        self.stop_waiting()
        before = {e.id for e in self._events}
        kept = self._kept
        self._events, self._kept = self._undo.pop()
        self._btn_undo.setEnabled(bool(self._undo))
        # Show what came back: a deleted event, or the suggestion that was decided.
        back = [("event", e.id) for e in self._events if e.id not in before]
        back += [("suggestion", k) for k, s in kept.items() if self._kept.get(k) != s]
        self._after_change()
        for item in back:
            if self._get(item) is not None:
                self.select(item, seek=False)
                break

    def mark(self, event_type: str) -> None:
        """A new event of this type at the current moment."""
        if self._session is None:
            return
        self.commit_edit()
        hw = float(self._half_width.value())
        tp = self._session.ms_at(self._current_index)
        ev = AnnotationEvent(
            event_type=event_type,
            timepoint_ms=tp,
            start_ms=tp - hw,
            end_ms=tp + hw,
            range_half_width_ms=hw,
            row_index=self._current_index,
        )
        ev.arena_frame, ev.l_eye_frame, ev.r_eye_frame = self._session.frame_ids_at(self._current_index)
        self._before_change()
        self._events.append(ev)
        self._refresh_list()
        self.select(("event", ev.id), seek=False)
        self.events_changed.emit()

    def _mark_event(self) -> None:
        self.mark(self.current_type())

    def _delete_selected(self) -> None:
        thing = self.selected()
        if not isinstance(thing, AnnotationEvent):
            return
        row = self._ids.index(self._selected) if self._selected in self._ids else 0
        self._before_change()
        self._events = [e for e in self._events if e.id != thing.id]
        self._refresh_list()
        if self._ids:
            self.select(self._ids[min(row, len(self._ids) - 1)], seek=False)
        self.events_changed.emit()

    def _apply_edit_to_selected(self) -> None:
        thing = self.selected()
        if thing is None:
            return
        note = self._edit_note.text()
        start, end = float(self._edit_start.value()), float(self._edit_end.value())
        # The fields show two decimals: compare at that precision, so that only looking at an
        # event never changes its times.
        new_start = abs(start - round(thing.start_ms, 2)) > 0.004
        new_end = abs(end - round(thing.end_ms, 2)) > 0.004
        if note == thing.note and not (new_start or new_end):
            return
        self._change(thing, note=note, start=start if new_start else None, end=end if new_end else None)

    def set_edge(self, edge: str) -> None:
        """``start`` or ``end`` of the selected one is the current moment."""
        thing = self.selected()
        if thing is None or self._session is None:
            self.said.emit("Select an event or a suggestion first (N, P, or click one).")
            return
        self.commit_edit()
        self._change(self.selected(), **{edge: self._session.ms_at(self._current_index)})

    def _change(self, thing, *, note=None, start=None, end=None, event_type=None) -> None:
        self._before_change()
        note = thing.note if note is None else note
        event_type = thing.event_type if event_type is None else event_type
        a = thing.start_ms if start is None else start
        b = thing.end_ms if end is None else end
        at = thing.timepoint_ms
        if start is not None or end is not None:
            width = thing.end_ms - thing.start_ms
            if b < a:  # one edge was moved past the other: move the whole event with it
                a, b = (a, a + width) if start is not None else (b - width, b)
            # A detector's moment (a touch, a head move's start) is measured, so it stays while it
            # is inside. The moment of an event marked by hand is the middle of it.
            measured = isinstance(thing, Suggestion) or thing.detector
            if not (measured and a <= at <= b):
                at = 0.5 * (a + b)
        if isinstance(thing, Suggestion):
            self._kept[thing.key] = thing.changed(
                note=note, event_type=event_type, start_ms=a, end_ms=b, timepoint_ms=at
            )
        else:
            thing.note, thing.event_type = note, event_type
            if (a, b) != (thing.start_ms, thing.end_ms):
                thing.start_ms, thing.end_ms, thing.timepoint_ms = a, b, at
                thing.range_half_width_ms = 0.5 * (b - a)
                self._follow_time(thing)
        self._after_change()

    def _follow_time(self, ev: AnnotationEvent) -> None:
        """Point the event's row and video frames at its time (Event Explorer reads by frame)."""
        ev.row_index = self._session.index_at_ms(ev.timepoint_ms)
        frames = (None, None, None)
        if ev.row_index is not None:
            frames = self._session.frame_ids_at(ev.row_index)
        ev.arena_frame, ev.l_eye_frame, ev.r_eye_frame = frames

    # ------------------------------------------------------------ types by number
    def number(self, digit: int) -> None:
        """A number key: marks that type, or gives it to the selected one after T or A."""
        waiting = self._waiting
        self.stop_waiting()
        if not 1 <= digit <= min(len(self._types), MAX_KEYS):
            self.said.emit(f"No event type has the number {digit}.")
            return
        event_type = self._types[digit - 1]
        if waiting is None:
            self._type_combo.setCurrentIndex(digit - 1)
            self.mark(event_type)
        elif waiting == "accept":
            self._accept(event_type)
        elif self.selected() is not None:
            self._change(self.selected(), event_type=event_type)
            self.said.emit(f"Now: {event_type}")

    def wait_for_type(self, what: str = "retype") -> None:
        if self.selected() is None:
            self.said.emit("Select an event or a suggestion first (N, P, or click one).")
            return
        self.commit_edit()
        self._waiting = what
        keys = "   ".join(f"{i + 1} {t}" for i, t in enumerate(self._types[:MAX_KEYS]))
        self.said.emit(f"Which type?   {keys}")

    def stop_waiting(self) -> None:
        if self._waiting is not None:
            self._waiting = None
            self.said.emit("")

    def rename_types(self, renamed: dict[str, str]) -> int:
        """Give marked events their type's new name; returns how many changed."""
        hits = [e for e in self._events if e.event_type in renamed]
        if hits:
            self._before_change()
            for e in hits:
                e.event_type = renamed[e.event_type]
            self._after_change()
        return len(hits)

    # ------------------------------------------------------------ deciding
    def accept(self) -> None:
        self.commit_edit()
        thing = self.selected()
        if not isinstance(thing, Suggestion):
            self.said.emit("Select a suggestion first (N or P goes to the next or previous one).")
        elif not thing.event_type:
            self.wait_for_type("accept")
        else:
            self._accept(thing.event_type)

    def _accept(self, event_type: str) -> None:
        s = self.selected()
        if not isinstance(s, Suggestion) or self._session is None:
            return
        ev = AnnotationEvent(
            event_type=event_type,
            timepoint_ms=s.timepoint_ms,
            start_ms=s.start_ms,
            end_ms=s.end_ms,
            range_half_width_ms=0.5 * (s.end_ms - s.start_ms),
            note=s.note,
            source=s.detector,
            detector={
                "name": s.detector,
                "found": list(s.as_found),
                "suggested_type": s.event_type,
                "settings": dict(s.settings),
                "decision": "accepted",
                "decided_at": _now(),
            },
        )
        self._follow_time(ev)
        after = self._next_open(s)
        self._before_change()
        self._events.append(ev)
        self._kept.pop(s.key, None)
        self._decided(after)

    def reject(self) -> None:
        self.commit_edit()
        s = self.selected()
        if not isinstance(s, Suggestion) or s.status == "rejected":
            self.said.emit("Select a suggestion first (N or P goes to the next or previous one).")
            return
        after = self._next_open(s)
        self._before_change()
        self._kept[s.key] = s.changed(status="rejected", decided_at=_now())
        self._decided(after)

    def _next_open(self, s: Suggestion) -> ItemId | None:
        """The one to go to after deciding on ``s``: the next shown, else the first one left."""
        left = [(i, t) for i, t in self._items()
                if isinstance(t, Suggestion) and t.status == s.status and t.key != s.key]
        later = [i for i, t in left if t.timepoint_ms >= s.timepoint_ms]
        return later[0] if later else (left[0][0] if left else None)

    def _decided(self, after: ItemId | None) -> None:
        self._set_selected(None)
        self._after_change()
        if after is not None:
            self.select(after)
        elif not self.open_suggestions():
            self.said.emit("Every suggestion is reviewed.")
        else:
            self.said.emit("Nothing left to review with this filter.")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _source(thing) -> str:
    return thing.detector if isinstance(thing, Suggestion) else (thing.source or BY_HAND)


def _swatch(color: str, hollow: bool = False) -> QtGui.QIcon:
    pix = QtGui.QPixmap(24, 24)
    pix.setDevicePixelRatio(2.0)
    pix.fill(QtCore.Qt.GlobalColor.transparent)
    p = QtGui.QPainter(pix)
    p.setPen(QtGui.QPen(QtGui.QColor(color), 2))
    p.setBrush(QtCore.Qt.BrushStyle.NoBrush if hollow else QtGui.QColor(color))
    p.drawRect(QtCore.QRectF(2, 2, 8, 8))
    p.end()
    return QtGui.QIcon(pix)
