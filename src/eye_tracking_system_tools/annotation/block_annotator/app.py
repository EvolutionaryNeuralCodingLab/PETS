"""Block Annotator main window and application entry."""

from __future__ import annotations

import argparse
import html
import os
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from eye_tracking_system_tools.annotation.block_annotator.annotation_panel import (
    AnnotationPanel,
)
from eye_tracking_system_tools.annotation.shared.block_loader import (
    find_blocks_with_sync,
    infer_metadata,
    load_block_session,
)
from eye_tracking_system_tools.annotation.block_annotator.eye_plots import EyePlots
from eye_tracking_system_tools.annotation.block_annotator.eye_traces import load_eye_traces
from eye_tracking_system_tools.annotation.block_annotator.config_io import (
    default_config_path,
    ensure_config_template,
    load_config,
    save_config,
)
from eye_tracking_system_tools.annotation.shared.models import (
    BlockSession,
    first_timeline_index_with_frame,
)
from eye_tracking_system_tools.annotation.shared.persistence import (
    AnnotationStore,
)
from eye_tracking_system_tools.annotation.shared.playback_controller import (
    PlaybackController,
)
from eye_tracking_system_tools.annotation.block_annotator.position_qc_review import (
    CORR_COLOR,
    DECISION_KEYS,
    ORIG_COLOR,
    PositionQcPanel,
    load_review,
    timeline_index_for_frame,
)
from eye_tracking_system_tools.annotation.block_annotator import detect
from eye_tracking_system_tools.annotation.block_annotator.dialogs import (
    EventTypesDialog,
    SuggestionSettingsDialog,
)
from eye_tracking_system_tools.annotation.block_annotator.lanes import signal_lanes, type_color
from eye_tracking_system_tools.annotation.block_annotator.manual import MANUAL
from eye_tracking_system_tools.annotation.block_annotator.saccade_times import SaccadeCount
from eye_tracking_system_tools.annotation.block_annotator.suggestion_store import SuggestionStore
from eye_tracking_system_tools.annotation.block_annotator.timefmt import format_time
from eye_tracking_system_tools.annotation.block_annotator.timeline import Lane, Mark, Timeline
from eye_tracking_system_tools.annotation.block_annotator.trace_widget import TraceWidget
from eye_tracking_system_tools.annotation.block_annotator.video_area import VideoArea
from eye_tracking_system_tools.annotation.block_annotator.view_menu import (
    SETTINGS_APP,
    SETTINGS_ORG,
    ViewMenu,
)


SETTLE_MS = 120  # this long without a new frame counts as standing still


def _ellipse_frame_col(df, preferred: str) -> str:
    if df is None:
        return preferred
    for name in (preferred, "eye_frame", "Eye_frame"):
        if name in df.columns:
            return name
    return preferred


def _frame_text(frame: int | None) -> str:
    return "none" if frame is None else str(frame)


class SignalReader(QtCore.QThread):
    """Reads the block's signals in the background, so opening a block does not wait for them."""

    ready = QtCore.pyqtSignal(object)
    saccades_ready = QtCore.pyqtSignal(object, str)  # times or None, and why there are none

    def __init__(self, block_path: Path, parent=None):
        super().__init__(parent)
        self.block_path = Path(block_path)
        self._saccades = SaccadeCount(self.block_path)

    def run(self) -> None:
        try:
            signals = detect.read_signals(self.block_path)
        except Exception as e:  # noqa: BLE001 - the window works without them; it says why
            signals = detect.BlockSignals(missing={"suggestions": f"{type(e).__name__}: {e}"})
        self.ready.emit(signals)
        try:
            self.saccades_ready.emit(*self._saccades.run())
        except (OSError, ValueError) as e:
            self.saccades_ready.emit(None, str(e))

    def stop(self) -> None:
        """Do not wait for the saccades: nobody needs them any more."""
        self._saccades.stop()


class StartupDialog(QtWidgets.QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Block Annotator — Setup")
        self.output_folder: Path | None = None
        self.config_path: Path | None = None
        self.block_path: Path | None = None

        layout = QtWidgets.QFormLayout(self)
        self._out_edit = QtWidgets.QLineEdit()
        self._cfg_edit = QtWidgets.QLineEdit()
        self._block_edit = QtWidgets.QLineEdit()
        out_btn = QtWidgets.QPushButton("Browse…")
        cfg_btn = QtWidgets.QPushButton("Browse…")
        block_btn = QtWidgets.QPushButton("Browse…")

        out_row = QtWidgets.QHBoxLayout()
        out_row.addWidget(self._out_edit)
        out_row.addWidget(out_btn)
        cfg_row = QtWidgets.QHBoxLayout()
        cfg_row.addWidget(self._cfg_edit)
        cfg_row.addWidget(cfg_btn)
        block_row = QtWidgets.QHBoxLayout()
        block_row.addWidget(self._block_edit)
        block_row.addWidget(block_btn)

        layout.addRow("Output folder (required):", out_row)
        layout.addRow("Config YAML (optional):", cfg_row)
        layout.addRow("Block folder:", block_row)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel
        )
        layout.addRow(buttons)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)

        out_btn.clicked.connect(self._pick_output)
        cfg_btn.clicked.connect(self._pick_config)
        block_btn.clicked.connect(self._pick_block)

    def _pick_output(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Output folder")
        if path:
            self._out_edit.setText(path)
            tpl = Path(path) / "annotator_config.yaml"
            if not self._cfg_edit.text():
                self._cfg_edit.setPlaceholderText(str(tpl))

    def _pick_config(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Config file", filter="YAML (*.yaml *.yml)"
        )
        if path:
            self._cfg_edit.setText(path)

    def _pick_block(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Block folder")
        if path:
            self._block_edit.setText(path)

    def _accept(self) -> None:
        out = self._out_edit.text().strip()
        if not out:
            QtWidgets.QMessageBox.warning(self, "Setup", "Output folder is required.")
            return
        self.output_folder = Path(out)
        cfg = self._cfg_edit.text().strip()
        self.config_path = Path(cfg) if cfg else None
        block = self._block_edit.text().strip()
        if not block:
            QtWidgets.QMessageBox.warning(self, "Setup", "Block folder is required.")
            return
        self.block_path = Path(block)
        self.accept()


class BlockAnnotatorWindow(QtWidgets.QMainWindow):
    def __init__(
        self,
        output_folder: Path,
        config_path: Path | None,
        block_path: Path | None = None,
        qc_review: Path | None = None,
        settings: QtCore.QSettings | None = None,
        event_id: str | None = None,
    ):
        super().__init__()
        self._settings = settings or QtCore.QSettings(SETTINGS_ORG, SETTINGS_APP)
        self._qc_review = None
        self._qc_loop: tuple[int, int] | None = None
        self.setWindowTitle("PETS Block Annotator")
        self._output_folder = Path(output_folder)
        self._config_path = config_path
        self._session: BlockSession | None = None
        self._store: AnnotationStore | None = None
        self._suggestion_store: SuggestionStore | None = None
        self._signals: detect.BlockSignals | None = None
        self._reader: SignalReader | None = None
        self._old_readers: list[SignalReader] = []
        self._lanes: list[Lane] = []
        self._lanes_note = ""
        self._loop: tuple[int, int] | None = None
        self._speed_before_loop = 1.0
        self._settings_dialog: SuggestionSettingsDialog | None = None
        self._config_given = config_path is not None
        self._unsaved = False
        self._arena_index = 0

        ensure_config_template(self._output_folder)
        self._config = load_config(self._config_path, self._output_folder)
        if self._config_path is None:
            self._config_path = default_config_path(self._output_folder)
        self._detect = detect.DetectSettings.from_dict(self._config.suggestions)

        self._playback = PlaybackController(self)
        self._settle = QtCore.QTimer(self, singleShot=True, interval=SETTLE_MS)
        self._settle.timeout.connect(self._update_frame)
        self._build_ui()
        self._wire_signals()

        if qc_review is not None:
            self.open_qc_review(Path(qc_review), block_path=block_path)
        elif block_path is not None:
            self._load_block_path(Path(block_path))
        else:
            self.statusBar().showMessage(
                "Use File → Open block to load data.", 0
            )
        if event_id and not self._annotation.select(("event", event_id)):
            self.statusBar().showMessage("That event is no longer in this block's annotations.", 10000)

    def _build_ui(self) -> None:
        central = QtWidgets.QWidget()
        central.setFocusPolicy(QtCore.Qt.FocusPolicy.ClickFocus)  # a click gives the keys back
        self.setCentralWidget(central)
        root = QtWidgets.QVBoxLayout(central)
        root.setContentsMargins(8, 6, 8, 4)

        self._videos = VideoArea()
        self._arena_panel, self._left_panel, self._right_panel = self._videos.panels()
        self._arena_combo = self._videos.arena_combo

        self._eye_plots = EyePlots()
        self._annotation = AnnotationPanel()
        self._side = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self._side.addWidget(self._eye_plots)
        self._side.addWidget(self._annotation)
        self._side.setChildrenCollapsible(False)

        self._split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self._split.addWidget(self._videos)
        self._split.addWidget(self._side)
        self._split.setChildrenCollapsible(False)
        root.addWidget(self._split, stretch=4)

        self._trace = TraceWidget()
        self._trace.set_active(False)
        root.addWidget(self._trace, stretch=1)
        self._timeline = Timeline()
        root.addWidget(self._timeline)
        root.addLayout(self._build_transport())

        file_menu = self.menuBar().addMenu("File")
        file_menu.addAction("Open block…", self._menu_open_block)
        file_menu.addAction("Change output folder…", self._menu_output_folder)
        file_menu.addAction("Open position QC review…", self._menu_open_qc_review)
        file_menu.addAction("Save now", self._annotation.save_now)
        file_menu.addSeparator()
        file_menu.addAction("Exit", self.close)

        events_menu = self.menuBar().addMenu("Events")
        events_menu.addAction("Edit event types…", self._menu_event_types)
        events_menu.addAction("Suggestions…", self._menu_suggestions)

        self._view = ViewMenu(self.menuBar().addMenu("View"), self._settings, self)

        help_menu = self.menuBar().addMenu("Help")
        help_menu.addAction("How to use…", self._show_manual)
        help_menu.addAction("Keyboard shortcuts…", self._show_keyboard_help)

        self._qc_panel = PositionQcPanel()
        self._qc_dock = QtWidgets.QDockWidget("Position QC review", self)
        self._qc_dock.setWidget(self._qc_panel)
        self.addDockWidget(QtCore.Qt.DockWidgetArea.RightDockWidgetArea, self._qc_dock)
        self._qc_dock.hide()
        self._qc_panel.seek_frame.connect(self._qc_seek_frame)
        self._qc_panel.loop_changed.connect(self._qc_set_loop)
        self._qc_panel.keypoints_toggled.connect(self._qc_apply_keypoints)

        # What is on screen, always; passing messages cover it for a few seconds.
        self._where = QtWidgets.QLabel("")
        self.statusBar().addWidget(self._where)
        self._save_state = QtWidgets.QLabel("")
        self.statusBar().addPermanentWidget(self._save_state)
        self._setup_shortcuts()

    def _build_transport(self) -> QtWidgets.QHBoxLayout:
        def button(text: str, tip: str, width: int) -> QtWidgets.QPushButton:
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.setFixedWidth(width)
            row.addWidget(b)
            return b

        row = QtWidgets.QHBoxLayout()
        self._btn_reverse_play = button("◀ Rev", "Play backwards (R)", 78)
        self._btn_jump_back = button("◀◀", "Jump back (Shift+Left)", 48)
        self._btn_step_back = button("◀ 1", "One frame back (Left)", 48)
        self._btn_play = button("▶ Play", "Play or pause (Space)", 84)
        self._btn_step_fwd = button("1 ▶", "One frame forward (Right)", 48)
        self._btn_jump_fwd = button("▶▶", "Jump forward (Shift+Right)", 48)

        self._btn_previous = button("⏮ Prev", "Previous event or suggestion in the list (P)", 78)
        self._btn_next = button("Next ⏭", "Next event or suggestion in the list (N)", 78)
        self._btn_loop = button("⟳ Loop", "Play the selected one again and again, slowly (L)", 78)
        self._btn_loop.setCheckable(True)
        row.addStretch(1)
        self._hud = QtWidgets.QLabel("—")
        self._hud.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        row.addWidget(self._hud)

        self._speed = QtWidgets.QDoubleSpinBox()
        self._speed.setRange(0.05, 4.0)
        self._speed.setSingleStep(0.05)
        self._speed.setValue(1.0)
        self._speed.setPrefix("speed ")
        self._speed.setSuffix("×")
        row.addWidget(self._speed)
        self._jump_step = QtWidgets.QSpinBox()
        self._jump_step.setRange(1, 1_000_000)
        self._jump_step.setValue(10)
        self._jump_step.setPrefix("jump ")
        self._jump_step.setSuffix(" frames")
        row.addWidget(self._jump_step)
        for spin in (self._speed, self._jump_step):
            spin.lineEdit().returnPressed.connect(self._give_keys_back)
        return row

    def _give_keys_back(self) -> None:
        """After Enter in a field, the keyboard drives the video again."""
        self.centralWidget().setFocus()

    def _wire_signals(self) -> None:
        self._btn_play.clicked.connect(self._toggle_play)
        self._btn_reverse_play.clicked.connect(self._toggle_reverse_play)
        self._btn_step_back.clicked.connect(self._step_back_one)
        self._btn_step_fwd.clicked.connect(self._step_forward_one)
        self._btn_jump_back.clicked.connect(self._step_back_jump)
        self._btn_jump_fwd.clicked.connect(self._step_forward_jump)
        self._btn_previous.clicked.connect(lambda: self._annotation.go(-1))
        self._btn_next.clicked.connect(lambda: self._annotation.go(+1))
        self._btn_loop.clicked.connect(self._toggle_loop)
        self._speed.valueChanged.connect(self._playback.set_speed)
        self._timeline.seek.connect(self._seek_ms)
        self._timeline.mark_clicked.connect(self._annotation.select)
        self._playback.index_changed.connect(self._on_index)
        self._playback.playing_changed.connect(self._on_playing_changed)
        self._arena_combo.currentIndexChanged.connect(self._on_arena_changed)
        self._videos.swapped_changed.connect(lambda on: self._view.set_on("swap_eyes", on))
        self._view.changed.connect(self._apply_view)
        self._view.reset_layout.connect(self._standard_layout)
        self._annotation.seek_requested.connect(self._seek_ms)
        self._annotation.save_requested.connect(self._on_save_requested)
        self._annotation.events_changed.connect(self._autosave)
        self._annotation.entered.connect(self._give_keys_back)
        self._annotation.items_changed.connect(self._show_marks)
        self._annotation.selected_changed.connect(self._timeline.set_selected)
        self._annotation.said.connect(self._say)
        self._standard_layout()
        self._restore_layout()
        self._apply_view()

    # ------------------------------------------------------------ layout and view
    def _standard_layout(self) -> None:
        self._videos.reset_sizes()
        self._split.setStretchFactor(0, 1)
        self._split.setStretchFactor(1, 0)
        self._split.setSizes([940, 330])
        self._side.setStretchFactor(0, 1)
        self._side.setStretchFactor(1, 1)
        self._side.setSizes([360, 400])

    def _splitters(self) -> dict[str, QtWidgets.QSplitter]:
        return {"videos": self._videos, "split": self._split, "side": self._side}

    def _restore_layout(self) -> None:
        for name, splitter in self._splitters().items():
            state = self._settings.value(f"layout/{name}")
            if state is not None:
                splitter.restoreState(state)

    def restore_window_size(self) -> None:
        """The size and place the window had last time, else the standard size."""
        self.resize(1280, 900)
        geometry = self._settings.value("layout/window")
        if geometry is not None:
            self.restoreGeometry(geometry)

    def _save_layout(self) -> None:
        for name, splitter in self._splitters().items():
            self._settings.setValue(f"layout/{name}", splitter.saveState())
        self._settings.setValue("layout/window", self.saveGeometry())

    def _apply_view(self) -> None:
        view = self._view
        self._videos.set_swapped(view.is_on("swap_eyes"))
        for side in ("left", "right"):
            panel = self._videos.eye(side)
            panel.set_flip_horizontal(view.is_on(f"{side}_flip_h"))
            panel.set_flip_vertical(view.is_on(f"{side}_flip_v"))
            # While an eye's position is reviewed, the block's own ellipse (from older files)
            # would be a third one beside the two under review.
            reviewed = self._qc_review is not None and self._qc_review.eye == side
            panel.set_show_annotations(view.is_on("tracked_pupil") and not reviewed)
            panel.set_display_limits(view.value("eye_max_width"), 0)
        self._arena_panel.set_display_limits(view.value("arena_max_width"), 0)
        self._eye_plots.set_mirrored(
            *({s: view.is_on(f"{s}_flip_{way}") for s in ("left", "right")} for way in "hv")
        )
        self._eye_plots.set_half_window_ms(view.value("eye_plot_half_ms"))
        self._eye_plots.setVisible(view.is_on("eye_plots"))
        if view.is_on("oe_trace") == self._trace.isHidden():
            self._show_oe_trace(view.is_on("oe_trace"))
        self._update_frame()

    def _single_step_rows(self) -> int:
        return max(1, int(self._config.step_rows))

    def _jump_step_rows(self) -> int:
        return max(1, int(self._jump_step.value()))

    def _step_back_one(self) -> None:
        self._playback.step(-self._single_step_rows())

    def _step_forward_one(self) -> None:
        self._playback.step(self._single_step_rows())

    def _step_back_jump(self) -> None:
        self._playback.step(-self._jump_step_rows())

    def _step_forward_jump(self) -> None:
        self._playback.step(self._jump_step_rows())

    def _toggle_play(self) -> None:
        self._playback.toggle_play(forward=True)

    def _toggle_reverse_play(self) -> None:
        self._playback.toggle_play(forward=False)

    def _mark_event_shortcut(self) -> None:
        self._annotation._btn_mark.click()

    def _on_playing_changed(self, playing: bool) -> None:
        if playing and self._playback.forward:
            self._btn_play.setText("⏸ Pause")
            self._btn_reverse_play.setText("◀ Rev")
        elif playing and not self._playback.forward:
            self._btn_play.setText("▶ Play")
            self._btn_reverse_play.setText("⏸ Rev")
        else:
            self._btn_play.setText("▶ Play")
            self._btn_reverse_play.setText("◀ Rev")
            self._end_loop()

    def _on_index(self, index: int) -> None:
        if self._qc_loop_wrap(index) or self._loop_wrap(index):
            return
        self._update_frame(moving=True)
        self._annotation.set_timeline_index(index)

    def _seek_ms(self, ms: float) -> None:
        if self._session is None:
            return
        idx = int(np.searchsorted(self._session.ms_axis, ms, side="left"))
        idx = max(0, min(idx, self._session.n - 1))
        self._playback.pause()
        self._playback.set_index(idx)

    def _show_oe_trace(self, shown: bool) -> None:
        self._trace.set_active(shown)
        if shown and self._session is not None:
            self._trace.set_recording(
                self._session.oe_rec,
                self._session.ms_axis,
                populate=True,
            )
            self._trace.set_playhead_ms(self._session.ms_at(self._playback.index))

    def _update_frame(self, *, moving: bool = False) -> None:
        """Show the current moment. While ``moving`` the videos are drawn quickly, and once more
        at full quality when it stops."""
        if self._session is None:
            return
        if moving:
            self._settle.start()
        i = self._playback.index
        arena_f, le_f, re_f = self._session.frame_ids_at(i)
        ms = self._session.ms_at(i)
        self._trace.set_playhead_ms(ms)
        self._eye_plots.set_ms(ms)
        self._timeline.set_ms(ms)
        self._hud.setText(
            f"<b>{format_time(ms, 2)}</b> of {format_time(self._session.ms_max, 0)}"
            f" &nbsp;({ms:.1f} ms)"
        )
        self._where.setText(
            f"{self._session.animal_call} block {self._session.block_num}  |  "
            f"row {i} of {self._session.n - 1}  |  frames: arena {_frame_text(arena_f)}, "
            f"left {_frame_text(le_f)}, right {_frame_text(re_f)}"
        )
        self._videos.show_frames((arena_f, le_f, re_f), fast=moving)

    # ------------------------------------------------------------ timeline and suggestions
    def _read_signals(self) -> None:
        """Start reading the block's signals; the lanes and suggestions appear when it is done."""
        self._signals, self._lanes, self._lanes_note = None, [], "Reading the block for the timeline…"
        self._show_marks()
        if self._reader is not None and self._reader.isRunning():
            self._reader.stop()
            self._old_readers.append(self._reader)  # still busy with the block before
        self._old_readers = [r for r in self._old_readers if r.isRunning()]
        self._reader = SignalReader(self._session.block_path, self)
        self._reader.ready.connect(self._signals_ready)
        self._reader.saccades_ready.connect(self._saccades_ready)
        self._reader.start()

    def _signals_ready(self, signals) -> None:
        if self.sender() is not self._reader or self._session is None:
            return  # another block was opened meanwhile
        self._signals = signals
        if self._settings_dialog is not None:
            self._settings_dialog.set_signals(signals)
        self._find_suggestions()

    def _saccades_ready(self, times, why: str) -> None:
        if self.sender() is not self._reader or self._signals is None:
            return
        self._signals.saccades_ms = times
        if why:
            self._signals.missing["saccades"] = why
        self._make_lanes()
        self._show_marks()

    def _make_lanes(self) -> None:
        self._lanes, self._lanes_note = signal_lanes(self._signals, self._detect, self._session.ms_max)

    def _find_suggestions(self) -> None:
        if self._signals is None or self._session is None:
            return
        self._make_lanes()
        half = self._config.default_range_half_width_ms
        self._annotation.set_found(detect.suggest(self._signals, self._detect, half))

    def _show_marks(self) -> None:
        """The lanes of the user's events and of what waits for review, above the others."""
        types = self._config.event_types

        def mark(item, thing, hollow):
            what = thing.event_type or getattr(thing, "detector", "")
            return Mark(
                thing.start_ms, thing.end_ms, type_color(thing.event_type, types),
                f"{what}, {format_time(thing.timepoint_ms, 2)}" + (f"\n{thing.note}" if thing.note else ""),
                item, hollow,
            )

        events = [mark(("event", e.id), e, False) for e in self._annotation.events()]
        waiting = [mark(("suggestion", s.key), s, True) for s in self._annotation.open_suggestions()]
        lanes = [Lane("Events", events, tip="What you marked or accepted.")]
        if waiting:
            lanes.append(Lane("To review", waiting, tip="Suggestions: accept with A, reject with X."))
        self._timeline.set_lanes(lanes + self._lanes, self._lanes_note)

    def _say(self, text: str) -> None:
        if text:
            # A question stays until it is answered.
            self.statusBar().showMessage(text, 0 if text.startswith("Which type?") else 6000)
        else:
            self.statusBar().clearMessage()

    def _menu_suggestions(self) -> None:
        if self._settings_dialog is not None:
            self._settings_dialog.close()
        dialog = SuggestionSettingsDialog(
            self._signals, self._detect, self._config.default_range_half_width_ms,
            self._config.event_types, self,
        )
        dialog.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        dialog.changed.connect(self._change_suggestions)
        dialog.destroyed.connect(lambda _=None, d=dialog: self._forget_dialog(d))
        self._settings_dialog = dialog
        dialog.show()

    def _forget_dialog(self, dialog) -> None:
        if self._settings_dialog is dialog:
            self._settings_dialog = None

    def _change_suggestions(self, settings: detect.DetectSettings, half_ms: float) -> None:
        self._detect = settings
        self._config.suggestions = settings.to_dict()
        if half_ms != self._config.default_range_half_width_ms:
            self._config.default_range_half_width_ms = half_ms
            self._annotation.set_half_width(half_ms)
        self._write_config()
        self._find_suggestions()

    def _write_config(self) -> bool:
        try:
            save_config(self._config_path, self._config)
        except OSError as e:
            self.statusBar().showMessage(
                f"Could not write {self._config_path}: {e.strerror or e}", 15000
            )
            return False
        return True

    def _use_config(self) -> None:
        """Another configuration is in force: types, lengths and thresholds follow it."""
        self._detect = detect.DetectSettings.from_dict(self._config.suggestions)
        if self._session is not None:
            self._session.config = self._config
            self._annotation.reload_event_types(self._config.event_types)
            self._annotation.set_half_width(self._config.default_range_half_width_ms)
        if self._settings_dialog is not None:
            self._settings_dialog.close()
        self._find_suggestions()

    # ------------------------------------------------------------ loop
    def _toggle_loop(self) -> None:
        if self._loop is not None:
            self._playback.pause()  # ends the loop
            return
        thing = self._annotation.selected()
        if thing is None or self._session is None:
            self._btn_loop.setChecked(False)
            self._say("Select an event or a suggestion first (N, P, or click one).")
            return
        self._playback.pause()
        axis, extra = self._session.ms_axis, self._detect.loop_extra_ms
        first = int(np.searchsorted(axis, thing.start_ms - extra, side="left"))
        last = int(np.searchsorted(axis, thing.end_ms + extra, side="right")) - 1
        first = min(max(first, 0), self._session.n - 1)
        last = min(max(last, first), self._session.n - 1)
        if last <= first:
            self._btn_loop.setChecked(False)
            return
        self._speed_before_loop = self._speed.value()
        self._speed.setValue(self._detect.loop_speed)
        self._playback.set_index(first)
        self._playback.play(forward=True)
        self._loop = (first, last)
        self._btn_loop.setChecked(True)

    def _end_loop(self) -> None:
        if self._loop is None:
            self._btn_loop.setChecked(False)
            return
        self._loop = None
        self._btn_loop.setChecked(False)
        self._speed.setValue(self._speed_before_loop)

    def _loop_wrap(self, index: int) -> bool:
        if self._loop is None or not self._playback.playing or self._loop[0] <= index <= self._loop[1]:
            return False
        self._playback.set_index(self._loop[0])
        return True

    def _current_arena_path(self) -> Path | None:
        if self._session is None or not self._session.arena_videos:
            return None
        idx = min(self._arena_index, len(self._session.arena_videos) - 1)
        return self._session.arena_videos[idx]

    def _on_arena_changed(self, index: int) -> None:
        self._arena_index = index
        if self._session and 0 <= index < len(self._session.arena_videos):
            self._arena_panel.set_video(self._session.arena_videos[index])
            self._update_frame()

    def _load_block_path(self, block_path: Path) -> None:
        if not self._ok_to_leave():
            return
        blocks = find_blocks_with_sync(block_path)
        if len(blocks) > 1:
            names = [str(b) for b in blocks]
            item, ok = QtWidgets.QInputDialog.getItem(
                self,
                "Select block",
                "Multiple blocks found:",
                names,
                0,
                False,
            )
            if not ok:
                return
            block_path = Path(item)
        elif len(blocks) == 1:
            block_path = blocks[0]

        try:
            animal, exp_date, block_num, _ = infer_metadata(block_path)
        except ValueError:
            animal, ok = QtWidgets.QInputDialog.getText(
                self, "Metadata", "Animal call:"
            )
            if not ok or not animal:
                return
            block_num, ok = QtWidgets.QInputDialog.getText(
                self, "Metadata", "Block number:"
            )
            if not ok:
                return
            exp_date = None

        try:
            session = load_block_session(
                block_path,
                self._output_folder,
                self._config,
                animal_call=animal,
                experiment_date=exp_date,
                block_num=block_num,
            )
        except FileNotFoundError as e:
            QtWidgets.QMessageBox.critical(self, "Load error", str(e))
            return
        except Exception as e:
            QtWidgets.QMessageBox.critical(
                self, "Load error", f"Failed to load block:\n{e}"
            )
            return

        files = self._open_files(self._output_folder, session)
        if files is None:
            return
        store, events, suggestion_store, kept = files

        if not session.arena_videos and not session.le_videos:
            QtWidgets.QMessageBox.warning(
                self,
                "Videos",
                "No arena or eye MP4 files found in this block.",
            )
        if session.oe_rec is None:
            QtWidgets.QMessageBox.information(
                self,
                "Open Ephys",
                "No OE recording found; trace panel will be empty.",
            )

        self._leave_qc_review()
        self._playback.pause()
        self._session = session
        self._store, self._suggestion_store = store, suggestion_store
        self._unsaved = False
        self._save_state.clear()
        self._annotation.set_session(session, events, kept)
        self._timeline.set_range(session.ms_min, session.ms_max)
        self._read_signals()

        self._playback.set_fps(session.config.playback_fps)
        self._playback.set_timeline(session.n, session.ms_axis)
        self._trace.set_recording(
            session.oe_rec, session.ms_axis, populate=self._view.is_on("oe_trace")
        )
        self._eye_plots.set_traces(load_eye_traces(session))

        # A block without one of the videos shows none, not the previous block's.
        self._arena_panel.set_video(next(iter(session.arena_videos), None))
        self._left_panel.set_video(next(iter(session.le_videos), None))
        self._right_panel.set_video(next(iter(session.re_videos), None))
        self._arena_index = 0
        self._arena_combo.blockSignals(True)
        self._arena_combo.clear()
        for p in session.arena_videos:
            self._arena_combo.addItem(p.stem, p)
            self._arena_combo.setItemData(
                self._arena_combo.count() - 1, str(p), QtCore.Qt.ItemDataRole.ToolTipRole
            )
        self._arena_combo.blockSignals(False)
        self._left_panel.set_ellipse_data(
            session.le_ellipse_df, _ellipse_frame_col(session.le_ellipse_df, "L_eye_frame")
        )
        self._right_panel.set_ellipse_data(
            session.re_ellipse_df, _ellipse_frame_col(session.re_ellipse_df, "R_eye_frame")
        )

        start_i = first_timeline_index_with_frame(session.final_sync_df)
        self._playback.set_index(start_i)
        self.statusBar().clearMessage()
        self.setWindowTitle(
            f"PETS Block Annotator — {session.animal_call} block {session.block_num}"
        )

    def _open_files(self, folder: Path, session: BlockSession):
        """The block's two files in ``folder`` and what is in them; None (after telling the user)
        if one cannot be read."""
        stores = AnnotationStore(folder, session), SuggestionStore(folder, session)
        out = []
        for store in stores:
            try:
                out += [store, store.load()]
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
                QtWidgets.QMessageBox.critical(
                    self,
                    "Annotations",
                    f"Could not read the annotations in\n{store.path}\n\n{e}\n\n"
                    "Nothing was changed.",
                )
                return None
        return out

    def _autosave(self) -> None:
        """Every mark, edit, delete and undo goes to the block's file right away."""
        self._save()

    def _save(self) -> bool:
        if self._store is None:
            return True
        self._unsaved = True
        try:
            path = self._store.save(self._annotation.events())
            record = self._annotation.record()
            if record is not None or self._suggestion_store.path.exists():
                empty = {"kept": [], "accepted": [], "to_review": []}
                self._suggestion_store.save({"settings": self._detect.to_dict(), **(record or empty)})
        except OSError as e:
            self._save_state.setText(f"<b style='color:#c0392b'>NOT SAVED</b>: {e.strerror or e}")
            return False
        self._unsaved = False
        self._save_state.setText("Saved")
        self._save_state.setToolTip(str(path))
        return True

    def _ok_to_leave(self) -> bool:
        """Save what is open. If that fails, go on only if the user says so."""
        if self._store is None:
            return True
        self._annotation.commit_edit()
        if not self._unsaved or self._save():
            return True
        button = QtWidgets.QMessageBox.StandardButton
        answer = QtWidgets.QMessageBox.question(
            self,
            "Annotations are not saved",
            f"The last changes could not be saved to\n{self._store.path}\n\n"
            "Go on and lose them?",
            button.Discard | button.Cancel,
            button.Cancel,
        )
        return answer == button.Discard

    def _on_save_requested(self) -> None:
        if self._store is None:
            return
        if self._save():
            QtWidgets.QMessageBox.information(
                self, "Saved", f"Annotations saved to:\n{self._store.path}"
            )
        else:
            QtWidgets.QMessageBox.warning(
                self, "Not saved", f"Could not save to:\n{self._store.path}"
            )

    def _menu_open_block(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Block folder")
        if path:
            self._load_block_path(Path(path))

    def _menu_output_folder(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Output folder")
        if path:
            self._change_output_folder(Path(path))

    def _change_output_folder(self, folder: Path) -> None:
        """Save here, then go on there: with that folder's events if it has any for this block."""
        if not self._ok_to_leave():
            return
        if self._session is not None:
            files = self._open_files(folder, self._session)
            if files is None:
                return
            store, events, suggestion_store, kept = files
            found = store.path.exists() or suggestion_store.path.exists()
            if found:
                self._annotation.set_session(self._session, events, kept)
            self._store, self._suggestion_store, self._unsaved = store, suggestion_store, False
            self._save_state.clear()
            self._session.output_folder = folder
        self._output_folder = folder
        if not self._config_given:
            # That folder's own types and settings; a new folder goes on with the present ones.
            self._config_path = default_config_path(folder)
            if self._config_path.exists():
                self._config = load_config(self._config_path, folder)
            else:
                self._write_config()
            self._use_config()
        if self._session is None:
            return
        if found:
            self.statusBar().showMessage(
                "This folder already has annotations for this block: showing those.", 10000
            )
        elif self._annotation.events() or self._annotation.record() is not None:
            self._save()

    def _menu_event_types(self) -> None:
        dialog = EventTypesDialog(self._config.event_types, self)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self._change_event_types(dialog.event_types(), dialog.renamed())

    def _change_event_types(self, types: list[str], renamed: dict[str, str]) -> None:
        used = {old: new for old, new in renamed.items() if old in self._annotation.event_types_used()}
        self._config.event_types = list(types)
        # A suggestion follows its type's new name.
        names = {n: renamed[getattr(self._detect, n)] for n in ("touch_type", "detection_type")
                 if getattr(self._detect, n) in renamed}
        self._detect = replace(self._detect, **names)
        self._config.suggestions = self._detect.to_dict()
        self._annotation.reload_event_types(types)
        saved = self._write_config()
        if used:
            button = QtWidgets.QMessageBox.StandardButton
            lines = "\n".join(f"{old}  →  {new}" for old, new in used.items())
            answer = QtWidgets.QMessageBox.question(
                self, "Edit event types",
                f"Events in this block have a type you renamed:\n\n{lines}\n\n"
                "Rename these events too? Other blocks keep the old name.",
                button.Yes | button.No, button.Yes,
            )
            if answer == button.Yes:
                self._annotation.rename_types(used)
        self._find_suggestions()
        self._annotation.refresh()
        if saved:
            self.statusBar().showMessage(f"Event types saved in {self._config_path.name}.", 8000)

    # ------------------------------------------------------------ position QC review
    def _menu_open_qc_review(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Position QC run folder (rerun_from_dlc)")
        if path:
            self.open_qc_review(Path(path))

    def open_qc_review(self, path: Path, block_path: Path | None = None) -> None:
        try:
            review = load_review(path)
        except Exception as e:  # noqa: BLE001 - shown to the user
            QtWidgets.QMessageBox.critical(self, "Position QC review", str(e))
            return
        want = Path(block_path) if block_path else review.block_path
        if self._session is None or Path(self._session.block_path).resolve() != want.resolve():
            self._load_block_path(want)
        if self._session is None or Path(self._session.block_path).resolve() != want.resolve():
            return  # the block did not open, or the user stayed on the current one
        self._save_qc_decisions()
        self._qc_review = review
        orig, corr = review.overlay_tables()
        panel = self._left_panel if review.eye == "left" else self._right_panel
        other = self._right_panel if review.eye == "left" else self._left_panel
        panel.set_extra_overlays([(orig, "eye_frame", ORIG_COLOR), (corr, "eye_frame", CORR_COLOR)])
        other.set_extra_overlays(None)
        other.set_keypoints(None)
        self._apply_view()
        self._qc_dock.show()
        self._qc_panel.set_review(review)
        self._qc_apply_keypoints(self._qc_panel.keypoints_shown())
        self.statusBar().showMessage(f"Position QC review: {review.n} segments from {review.folder}", 10000)

    def _qc_apply_keypoints(self, show: bool) -> None:
        if self._qc_review is None:
            return
        panel = self._left_panel if self._qc_review.eye == "left" else self._right_panel
        kp = None
        if show:
            self.statusBar().showMessage("Reading DLC points…", 0)
            QtWidgets.QApplication.processEvents()
            kp = self._qc_review.keypoints()
            self.statusBar().clearMessage()
            if kp is None:
                self.statusBar().showMessage(f"No DLC csv found: {self._qc_review.dlc_csv}", 10000)
        panel.set_keypoints(kp)
        self._update_frame()

    def _leave_qc_review(self) -> None:
        """Another block is opened: its videos must not show the old block's review."""
        if self._qc_review is None:
            return
        self._save_qc_decisions()
        self._qc_review = self._qc_loop = None
        for panel in (self._left_panel, self._right_panel):
            panel.set_extra_overlays(None)
            panel.set_keypoints(None)
        self._qc_dock.hide()
        self._apply_view()

    def _qc_frames(self):
        return self._session.final_sync_df[self._qc_review.frame_col].to_numpy(dtype=float)

    def _qc_seek_frame(self, frame: int) -> None:
        if self._session is None or self._qc_review is None:
            return
        self._playback.pause()
        self._playback.set_index(timeline_index_for_frame(self._qc_frames(), int(frame)))

    def _qc_set_loop(self, span) -> None:
        self._qc_loop = None if span is None else (int(span[0]), int(span[1]))

    def _qc_loop_wrap(self, index: int) -> bool:
        """While playing a looped segment, jump back to its start once past its end."""
        if self._qc_loop is None or self._qc_review is None or not self._playback.playing:
            return False
        f = self._session.final_sync_df[self._qc_review.frame_col].iloc[index]
        if not np.isfinite(f):
            return False
        first, last = self._qc_loop
        frames = self._qc_frames()
        if self._playback.forward and f > last:
            self._playback.set_index(timeline_index_for_frame(frames, first))
            return True
        if not self._playback.forward and f < first:
            self._playback.set_index(timeline_index_for_frame(frames, last))
            return True
        return False

    def _qc_key(self, text: str, action) -> None:
        """Review keys act only with a review open."""
        self._typed_or(text, lambda: action() if self._qc_review is not None else None)

    def _typed_or(self, text: str, action) -> None:
        """A key typed into a text or number field stays text; elsewhere it acts."""
        w = QtWidgets.QApplication.focusWidget()
        if isinstance(w, QtWidgets.QLineEdit):
            w.insert(text)
            return
        if isinstance(w, QtWidgets.QAbstractSpinBox):
            w.findChild(QtWidgets.QLineEdit).insert(text)
            return
        action()

    def _save_qc_decisions(self) -> None:
        if self._qc_review is not None and self._qc_review.counts()["pending"] < self._qc_review.n:
            self._qc_panel.save()

    def closeEvent(self, event) -> None:
        if not self._ok_to_leave():
            event.ignore()
            return
        self._save_qc_decisions()
        self._save_layout()
        self._playback.pause()
        if self._settings_dialog is not None:
            self._settings_dialog.close()
        for reader in [*self._old_readers, self._reader]:
            if reader is not None:
                reader.stop()
                reader.wait()  # a thread must not outlive its window
        super().closeEvent(event)

    def _video_keys(self) -> dict:
        key = QtCore.Qt.Key
        return {
            key.Key_Space: self._toggle_play,
            key.Key_BracketLeft: self._step_back_one,
            key.Key_BracketRight: self._step_forward_one,
            key.Key_BraceLeft: self._step_back_jump,
            key.Key_BraceRight: self._step_forward_jump,
            key.Key_R: self._toggle_reverse_play,
            key.Key_M: self._mark_event_shortcut,
            key.Key_N: lambda: self._annotation.go(+1),
            key.Key_P: lambda: self._annotation.go(-1),
            key.Key_L: self._toggle_loop,
            key.Key_A: self._annotation.accept,
            key.Key_X: self._annotation.reject,
            key.Key_I: lambda: self._annotation.set_edge("start"),
            key.Key_O: lambda: self._annotation.set_edge("end"),
            key.Key_T: self._annotation.wait_for_type,
        }

    def _drive(self, slot) -> None:
        """A letter key was pressed: from here on the keys drive the video, so a number that
        follows (T, then 2) is not typed into the field that had the focus."""
        if isinstance(QtWidgets.QApplication.focusWidget(), QtWidgets.QAbstractSpinBox):
            self._give_keys_back()
        slot()

    def _number_key(self, digit: str) -> None:
        """1 to 9 mark an event type; in Position QC review 1, 2, 3 and 0 decide there."""
        if self._qc_review is not None:
            if digit in DECISION_KEYS:
                self._qc_panel.decide(DECISION_KEYS[digit])
        elif digit != "0":
            self._annotation.number(int(digit))

    def _setup_shortcuts(self) -> None:
        def bind(key, slot):
            sc = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            sc.setContext(QtCore.Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(slot)

        for key, slot in self._video_keys().items():
            bind(key, lambda s=slot: self._drive(s))
        bind(QtCore.Qt.Key.Key_Escape, self._annotation.stop_waiting)
        for field in self.centralWidget().findChildren(QtWidgets.QAbstractSpinBox):
            field.installEventFilter(self)
        bind("Left", self._step_back_one)
        bind("Right", self._step_forward_one)
        bind("Shift+Left", self._step_back_jump)
        bind("Shift+Right", self._step_forward_jump)
        bind(QtGui.QKeySequence.StandardKey.Undo, self._annotation.undo)
        for digit in "0123456789":
            bind(digit, lambda d=digit: self._typed_or(d, lambda: self._number_key(d)))
        bind(QtCore.Qt.Key.Key_K, lambda: self._qc_key("k", self._qc_panel.toggle_keypoints))
        bind(QtCore.Qt.Key.Key_Comma, lambda: self._qc_key(",", lambda: self._qc_panel.step(-1)))
        bind(QtCore.Qt.Key.Key_Period, lambda: self._qc_key(".", lambda: self._qc_panel.step(+1)))

    def _show_manual(self) -> None:
        box = QtWidgets.QDialog(self)
        box.setWindowTitle("How to use the Block Annotator")
        box.resize(640, 640)
        layout = QtWidgets.QVBoxLayout(box)
        page = QtWidgets.QTextBrowser()
        page.setHtml(MANUAL)
        layout.addWidget(page)
        box.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        box.show()

    def _show_keyboard_help(self) -> None:
        jump = self._jump_step.value()
        types = ", ".join(f"{i + 1} {html.escape(t)}" for i, t in enumerate(self._config.event_types[:9]))
        text = f"""<h3>Block Annotator — keyboard shortcuts</h3>
<table>
<tr><td><b>Space</b></td><td>Play / pause (forward)</td></tr>
<tr><td><b>R</b></td><td>Reverse play / pause</td></tr>
<tr><td><b>Left / Right</b> (or <b>[ / ]</b>)</td><td>One frame back / forward</td></tr>
<tr><td><b>Shift+Left / Right</b> (or <b>{{ / }}</b>)</td>
<td>Jump {jump} frames (the number is set beside the speed)</td></tr>
<tr><td><b>N / P</b></td><td>Next / previous event or suggestion in the list</td></tr>
<tr><td><b>L</b></td><td>Loop the selected one in slow motion; again to stop</td></tr>
<tr><td colspan=2><i>Marking</i></td></tr>
<tr><td><b>1 to 9</b></td><td>Mark that event type now: {types}</td></tr>
<tr><td><b>M</b></td><td>Mark the type chosen in the list of types</td></tr>
<tr><td><b>I / O</b></td><td>The selected one starts / ends now</td></tr>
<tr><td><b>T</b>, then a number</td><td>Change the type of the selected one (Esc: leave it)</td></tr>
<tr><td><b>Ctrl+Z</b> (Cmd+Z on Mac)</td><td>Undo the last mark, edit, delete or decision</td></tr>
<tr><td colspan=2><i>Suggestions</i></td></tr>
<tr><td><b>A</b></td><td>Accept the selected suggestion and go to the next. A lost pupil has no type:
press its number after A</td></tr>
<tr><td><b>X</b></td><td>Reject it and go to the next</td></tr>
<tr><td colspan=2><i>Position QC review</i></td></tr>
<tr><td><b>1 / 2 / 3</b></td><td>Keep original / take correction / remove the segment</td></tr>
<tr><td><b>0</b></td><td>Back to pending</td></tr>
<tr><td><b>, / .</b></td><td>Previous / next segment</td></tr>
<tr><td><b>K</b></td><td>DLC points on / off (yellow = low likelihood, blue = high)</td></tr>
</table>
<p>While you type in a field, keys go to that field. Press <b>Enter</b> or click beside the
videos to use them for the video again.</p>
<p>Every change is saved right away. A file from before this session is first copied to
<b>_superseded_&lt;time&gt;_annotator</b> in the output folder.</p>
"""
        QtWidgets.QMessageBox.information(self, "Keyboard shortcuts", text)

    def eventFilter(self, watched, event) -> bool:
        """A number field has no use for M, Space and the like: they stay keys for the video."""
        if (
            event.type() == QtCore.QEvent.Type.ShortcutOverride
            and event.key() in self._video_keys()
            and isinstance(watched, QtWidgets.QAbstractSpinBox)
        ):
            event.ignore()
            return True
        return super().eventFilter(watched, event)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    default_block = os.environ.get("PETS_ANNOTATOR_BLOCK")
    default_output = os.environ.get("PETS_ANNOTATOR_OUTPUT")
    parser = argparse.ArgumentParser(description="PETS Block Annotator")
    parser.add_argument(
        "--block",
        type=Path,
        default=Path(default_block) if default_block else None,
        help="Block folder with analysis/final_sync_df.csv",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(default_output) if default_output else None,
        help="Annotation output folder",
    )
    parser.add_argument("--event", default=None, help="Id of an annotated event to go to")
    parser.add_argument("--config", type=Path, default=None, help="Config YAML path")
    parser.add_argument(
        "--qc-review",
        type=Path,
        default=None,
        help="rerun_from_dlc run folder: review its Position QC segments (block taken from it)",
    )
    parser.add_argument(
        "--dialog",
        action="store_true",
        help="Show startup dialog even when --block and --output are set",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    app = QtWidgets.QApplication(sys.argv)

    output_folder: Path | None = args.output
    config_path: Path | None = args.config
    block_path: Path | None = args.block

    if args.qc_review is not None and block_path is None and not args.dialog:
        block_path = load_review(args.qc_review).block_path
        output_folder = output_folder or Path(args.qc_review)

    if args.dialog or output_folder is None or block_path is None:
        dlg = StartupDialog()
        if output_folder is not None:
            dlg._out_edit.setText(str(output_folder))
        if config_path is not None:
            dlg._cfg_edit.setText(str(config_path))
        if block_path is not None:
            dlg._block_edit.setText(str(block_path))
        if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
            sys.exit(0)
        output_folder = dlg.output_folder
        config_path = dlg.config_path
        block_path = dlg.block_path

    assert output_folder is not None and block_path is not None

    win = BlockAnnotatorWindow(
        output_folder, config_path, block_path, qc_review=args.qc_review, event_id=args.event
    )
    win.restore_window_size()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
