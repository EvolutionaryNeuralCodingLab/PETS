"""The View menu: what is shown and how. Every choice is remembered for this user."""

from __future__ import annotations

from PyQt6 import QtCore, QtGui, QtWidgets

SETTINGS_ORG = "PETS"
SETTINGS_APP = "block_annotator"

SIDES = ("left", "right")
VIDEO_WIDTHS = (0, 320, 480, 640, 960, 1280)  # 0 = fill the space
EYE_PLOT_HALF_MS = (250, 500, 1000, 2000, 5000)


class ViewMenu(QtCore.QObject):
    """Builds the menu, holds the choices, and emits ``changed`` when one of them changes."""

    changed = QtCore.pyqtSignal()
    reset_layout = QtCore.pyqtSignal()

    def __init__(self, menu: QtWidgets.QMenu, settings: QtCore.QSettings, parent=None):
        super().__init__(parent)
        self._settings = settings
        self._checks: dict[str, QtGui.QAction] = {}
        self._choices: dict[str, tuple[QtGui.QActionGroup, int]] = {}

        self._check(menu, "swap_eyes", "Swap eyes", False)
        self._check(menu, "tracked_pupil", "Show tracked pupil", False)
        self._check(menu, "eye_plots", "Show eye plots", True)
        self._check(menu, "oe_trace", "Show Open Ephys trace (slow to load)", False)
        menu.addSeparator()
        self._choice(
            menu, "eye_plot_half_ms", "Eye plots cover", 1000,
            [(f"{v / 1000:g} s before and after", v) for v in EYE_PLOT_HALF_MS],
        )
        for side in SIDES:
            sub = menu.addMenu(f"Turn the {side} eye")
            self._check(sub, f"{side}_flip_h", "Mirror sideways", False)
            self._check(sub, f"{side}_flip_v", "Mirror up-down", False)
        widths = [("Fill the space", 0)] + [(f"{w} px", w) for w in VIDEO_WIDTHS[1:]]
        self._choice(menu, "eye_max_width", "Largest eye video", 0, widths)
        self._choice(menu, "arena_max_width", "Largest arena video", 0, widths)
        menu.addSeparator()
        menu.addAction("Back to the standard layout", self._reset)

    def _check(self, menu, key: str, text: str, default: bool) -> None:
        action = menu.addAction(text)
        action.setCheckable(True)
        action.setData(default)
        action.setChecked(self._settings.value(f"view/{key}", default, bool))
        action.toggled.connect(lambda on, k=key: self._store(k, bool(on)))
        self._checks[key] = action

    def _choice(self, menu, key: str, text: str, default: int, options) -> None:
        sub = menu.addMenu(text)
        group = QtGui.QActionGroup(sub)
        saved = self._settings.value(f"view/{key}", default, int)
        if saved not in [v for _, v in options]:
            saved = default
        for label, value in options:
            action = sub.addAction(label)
            action.setCheckable(True)
            action.setData(value)
            action.setChecked(value == saved)
            group.addAction(action)
        group.triggered.connect(lambda a, k=key: self._store(k, a.data()))
        self._choices[key] = (group, default)

    def _store(self, key: str, value) -> None:
        self._settings.setValue(f"view/{key}", value)
        self.changed.emit()

    def is_on(self, key: str) -> bool:
        return self._checks[key].isChecked()

    def set_on(self, key: str, on: bool) -> None:
        self._checks[key].setChecked(bool(on))

    def value(self, key: str) -> int:
        return self._choices[key][0].checkedAction().data()

    def set_value(self, key: str, value: int) -> None:
        for action in self._choices[key][0].actions():
            if action.data() == value:
                action.trigger()

    def _reset(self) -> None:
        for key, action in self._checks.items():
            action.setChecked(action.data())
        for key, (_, default) in self._choices.items():
            self.set_value(key, default)
        self.reset_layout.emit()
