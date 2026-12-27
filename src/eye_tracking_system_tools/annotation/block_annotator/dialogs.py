"""Two small windows: the event types, and the settings of the suggestions."""

from __future__ import annotations

from dataclasses import replace

from PyQt6 import QtCore, QtWidgets

from eye_tracking_system_tools.annotation.block_annotator import detect
from eye_tracking_system_tools.annotation.block_annotator.annotation_panel import MAX_KEYS
from eye_tracking_system_tools.annotation.block_annotator.detect import DetectSettings
from eye_tracking_system_tools.annotation.shared.models import DEFAULT_EVENT_TYPES

OLD_NAME = QtCore.Qt.ItemDataRole.UserRole


class EventTypesDialog(QtWidgets.QDialog):
    """Add, rename, reorder and remove. The first nine are on the keys 1 to 9."""

    def __init__(self, event_types: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Edit event types")
        layout = QtWidgets.QVBoxLayout(self)
        about = QtWidgets.QLabel(
            "The number is the key that marks the type. Double-click a name to change it. "
            "Removing a type never removes events."
        )
        about.setWordWrap(True)
        layout.addWidget(about)
        row = QtWidgets.QHBoxLayout()
        self._list = QtWidgets.QListWidget()
        self._list.setDragDropMode(QtWidgets.QAbstractItemView.DragDropMode.InternalMove)
        row.addWidget(self._list, stretch=1)
        side = QtWidgets.QVBoxLayout()
        for text, slot in (
            ("Add", self._add), ("Rename", self._rename), ("Remove", self._remove),
            ("Up", lambda: self._move(-1)), ("Down", lambda: self._move(1)),
            ("Use the defaults", self._defaults),
        ):
            b = QtWidgets.QPushButton(text)
            b.setAutoDefault(False)
            b.clicked.connect(slot)
            side.addWidget(b)
        side.addStretch()
        row.addLayout(side)
        layout.addLayout(row)
        self._problem = QtWidgets.QLabel("")
        self._problem.setStyleSheet("color: #c0392b")
        layout.addWidget(self._problem)
        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self._was = list(event_types)
        for name in event_types:
            self._append(name, name)
        self._list.setCurrentRow(0)
        self._list.model().rowsMoved.connect(self._renumber)
        self._renumber()

    def _append(self, name: str, old: str | None) -> QtWidgets.QListWidgetItem:
        item = QtWidgets.QListWidgetItem(name)
        item.setFlags(item.flags() | QtCore.Qt.ItemFlag.ItemIsEditable)
        item.setData(OLD_NAME, old)
        self._list.addItem(item)
        return item

    def _renumber(self, *_) -> None:
        for i in range(self._list.count()):
            key = f"Key {i + 1}" if i < MAX_KEYS else "No key: choose it from the list of types"
            self._list.item(i).setToolTip(key)
        shown = self._list.count() > MAX_KEYS
        self._problem.setText("Only the first nine types have a number key." if shown else "")

    def _add(self) -> None:
        item = self._append("New type", None)
        self._list.setCurrentItem(item)
        self._list.editItem(item)
        self._renumber()

    def _rename(self) -> None:
        if self._list.currentItem() is not None:
            self._list.editItem(self._list.currentItem())

    def _remove(self) -> None:
        self._list.takeItem(self._list.currentRow())
        self._renumber()

    def _move(self, step: int) -> None:
        row = self._list.currentRow()
        if row >= 0 and 0 <= row + step < self._list.count():
            item = self._list.takeItem(row)
            self._list.insertItem(row + step, item)
            self._list.setCurrentRow(row + step)
            self._renumber()

    def _defaults(self) -> None:
        old = {n.lower(): n for n in self._was}
        self._list.clear()
        for name in DEFAULT_EVENT_TYPES:
            self._append(name, old.get(name.lower()))
        self._renumber()

    def event_types(self) -> list[str]:
        return [self._list.item(i).text().strip() for i in range(self._list.count())]

    def renamed(self) -> dict[str, str]:
        """Old name -> new name, for the types that got another name."""
        pairs = ((self._list.item(i).data(OLD_NAME), self._list.item(i).text().strip())
                 for i in range(self._list.count()))
        return {old: new for old, new in pairs if old is not None and old != new}

    def _accept(self) -> None:
        names = self.event_types()
        if not names or "" in names:
            self._problem.setText("Every type needs a name, and at least one type must stay.")
        elif len({n.lower() for n in names}) < len(names):
            self._problem.setText("Two types have the same name.")
        else:
            self.accept()


class SuggestionSettingsDialog(QtWidgets.QDialog):
    """The detectors' settings. A change acts at once, and the counts follow it."""

    changed = QtCore.pyqtSignal(object, float)  # DetectSettings, half width in ms

    def __init__(self, signals, settings: DetectSettings, half_ms: float, event_types: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Suggestions")
        self._signals = signals
        self._names = list(event_types)
        self._wait = QtCore.QTimer(self, singleShot=True, interval=150)
        self._wait.timeout.connect(self._apply)
        layout = QtWidgets.QVBoxLayout(self)
        about = QtWidgets.QLabel(
            "Changes act at once on what you have not decided yet. What you accepted or rejected stays."
        )
        about.setWordWrap(True)
        layout.addWidget(about)
        self._fields: dict[str, QtWidgets.QWidget] = {}
        self._counts: dict[str, QtWidgets.QLabel] = {}

        def group(title, detector=None):
            box = QtWidgets.QGroupBox(title)
            form = QtWidgets.QFormLayout(box)
            layout.addWidget(box)
            if detector:
                self._counts[detector] = QtWidgets.QLabel()
                form.addRow("In this block:", self._counts[detector])
            return form

        def number(form, name, text, low, high, step, suffix, zero=""):
            spin = QtWidgets.QDoubleSpinBox()
            spin.setRange(low, high)
            spin.setSingleStep(step)
            spin.setDecimals(2 if step < 1 else 0)
            spin.setSuffix(suffix)
            spin.setKeyboardTracking(False)
            if zero:
                spin.setSpecialValueText(zero)
            spin.valueChanged.connect(self._wait.start)
            form.addRow(text, spin)
            self._fields[name] = spin

        def choice(form, name, text, options):
            combo = QtWidgets.QComboBox()
            for label, value in options:
                combo.addItem(label, value)
            combo.currentIndexChanged.connect(self._wait.start)
            form.addRow(text, combo)
            self._fields[name] = combo

        types = [(t, t) for t in dict.fromkeys([*event_types, settings.touch_type, settings.detection_type])]
        form = group("Screen touches", detect.TOUCH)
        choice(form, "touch_type", "Suggest them as:", types)
        form = group("Prey detection: first head move after the bug appears", detect.DETECTION)
        choice(form, "detection_type", "Suggest it as:", types)
        number(form, "detection_max_ms", "Latest after the bug:", 0, 60000, 100, " ms",
               "the strike, or the end of the trial")
        form = group("Lost pupil", detect.PUPIL)
        number(form, "pupil_min_ms", "Shortest:", 0, 60000, 10, " ms")
        number(form, "pupil_join_ms", "Join if closer than:", 0, 60000, 10, " ms")
        choice(form, "pupil_eyes", "Eyes:", [("either eye", "either"), ("both at the same time", "both")])
        form = group("Head moves", detect.HEAD)
        number(form, "head_speed", "Faster than:", 1, 2000, 5, " °/s")
        number(form, "head_min_ms", "Shortest:", 0, 60000, 10, " ms")
        number(form, "head_join_ms", "Join if closer than:", 0, 60000, 50, " ms")
        self._fields["head_review"] = QtWidgets.QCheckBox("Also suggest the other head moves for review")
        self._fields["head_review"].toggled.connect(self._wait.start)
        form.addRow(self._fields["head_review"])
        form = group("Events and loop")
        number(form, "half_ms", "A marked moment reaches:", 0, 60000, 10, " ms to each side")
        number(form, "loop_extra_ms", "Loop (L): extra time each side:", 0, 60000, 100, " ms")
        number(form, "loop_speed", "Loop speed:", 0.05, 4, 0.05, "×")

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Close)
        defaults = buttons.addButton("Back to defaults", QtWidgets.QDialogButtonBox.ButtonRole.ResetRole)
        defaults.clicked.connect(lambda: self._show_values(DetectSettings(), 100.0))
        buttons.rejected.connect(self.close)
        layout.addWidget(buttons)
        self._show_values(settings, half_ms)
        self._wait.stop()
        self._show_counts()

    def _show_values(self, settings: DetectSettings, half_ms: float) -> None:
        for name, field in self._fields.items():
            value = half_ms if name == "half_ms" else getattr(settings, name)
            if isinstance(field, QtWidgets.QComboBox):
                if field.findData(value) < 0:
                    field.addItem(value, value)
                field.setCurrentIndex(field.findData(value))
            elif isinstance(field, QtWidgets.QCheckBox):
                field.setChecked(value)
            else:
                field.setValue(value)

    def values(self) -> tuple[DetectSettings, float]:
        got = {}
        for name, field in self._fields.items():
            if isinstance(field, QtWidgets.QComboBox):
                got[name] = field.currentData()
            elif isinstance(field, QtWidgets.QCheckBox):
                got[name] = field.isChecked()
            else:
                got[name] = float(field.value())
        half_ms = got.pop("half_ms")
        return DetectSettings(**got), half_ms

    def set_signals(self, signals) -> None:
        self._signals = signals
        self._show_counts()

    def _apply(self) -> None:
        self._show_counts()
        self.changed.emit(*self.values())

    def closeEvent(self, event) -> None:
        if self._wait.isActive():  # the last change was a moment ago
            self._wait.stop()
            self._apply()
        super().closeEvent(event)

    def _show_counts(self) -> None:
        if self._signals is None:
            for label in self._counts.values():
                label.setText("still reading the block…")
            return
        settings, half_ms = self.values()
        found = detect.suggest(self._signals, replace(settings, head_review=False), half_ms)
        counts = {d: sum(x.detector == d for x in found) for d in detect.DETECTORS}
        counts[detect.HEAD] = len(detect.head_moves(self._signals, settings))
        missing = self._signals.missing
        reasons = {
            detect.TOUCH: missing.get("trials"),
            detect.DETECTION: missing.get("trials") or missing.get("head"),
            detect.HEAD: missing.get("head"),
            detect.PUPIL: None if self._signals.lost else "no tracked eye data",
        }
        for detector, label in self._counts.items():
            label.setText(f"<b>{counts[detector]}</b>" if not reasons[detector] else reasons[detector])
