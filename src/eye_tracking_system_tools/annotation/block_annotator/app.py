"""Block Annotator main window and application entry."""

from __future__ import annotations

import argparse
import os
import sys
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
from eye_tracking_system_tools.annotation.block_annotator.timefmt import format_time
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
        self._unsaved = False
        self._arena_index = 0

        ensure_config_template(self._output_folder)
        self._config = load_config(self._config_path, self._output_folder)
        if self._config_path is None:
            self._config_path = default_config_path(self._output_folder)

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
        root.addLayout(self._build_transport())

        file_menu = self.menuBar().addMenu("File")
        file_menu.addAction("Open block…", self._menu_open_block)
        file_menu.addAction("Change output folder…", self._menu_output_folder)
        file_menu.addAction("Open position QC review…", self._menu_open_qc_review)
        file_menu.addSeparator()
        file_menu.addAction("Add event type…", self._menu_add_event_type)
        file_menu.addSeparator()
        file_menu.addAction("Exit", self.close)

        self._view = ViewMenu(self.menuBar().addMenu("View"), self._settings, self)

        help_menu = self.menuBar().addMenu("Help")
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

        self._slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self._slider.setMinimum(0)
        self._slider.setMaximum(0)
        row.addWidget(self._slider, stretch=1)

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
        self._speed.valueChanged.connect(self._playback.set_speed)
        self._slider.valueChanged.connect(self._on_slider)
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

    def _on_slider(self, value: int) -> None:
        self._playback.pause()
        self._playback.set_index(value)

    def _on_index(self, index: int) -> None:
        if self._qc_loop_wrap(index):
            return
        self._slider.blockSignals(True)
        self._slider.setValue(index)
        self._slider.blockSignals(False)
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
        self._hud.setText(
            f"<b>{format_time(ms, 2)}</b> of {format_time(self._session.ms_max, 0)}"
            f" &nbsp;({ms:.1f} ms)"
        )
        self._where.setText(
            f"{self._session.animal_call} block {self._session.block_num}  |  "
            f"row {i} of {self._session.n - 1}  |  frames: arena {_frame_text(arena_f)}, "
            f"left {_frame_text(le_f)}, right {_frame_text(re_f)}"
        )
        for panel, frame in zip(self._videos.panels(), (arena_f, le_f, re_f)):
            panel.set_fast_scale(moving)
            panel.show_frame(frame)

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

        store = AnnotationStore(self._output_folder, session)
        events = self._read_events(store)
        if events is None:
            return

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
        self._session = session
        self._store = store
        self._unsaved = False
        self._save_state.clear()
        self._annotation.set_session(session, events)

        self._slider.setMaximum(max(0, session.n - 1))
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

    def _read_events(self, store: AnnotationStore):
        """The events in the store's file; None (after telling the user) if it cannot be read."""
        try:
            return store.load()
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
            QtWidgets.QMessageBox.critical(
                self,
                "Annotations",
                f"Could not read the annotations in\n{store.path}\n\n{e}\n\n"
                "Nothing was changed.",
            )
            return None

    def _autosave(self) -> None:
        """Every mark, edit, delete and undo goes to the block's file right away."""
        self._save()

    def _save(self) -> bool:
        if self._store is None:
            return True
        self._unsaved = True
        try:
            path = self._store.save(self._annotation.events())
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
            store = AnnotationStore(folder, self._session)
            found = store.path.exists()
            if found:
                events = self._read_events(store)
                if events is None:
                    return
                self._annotation.set_session(self._session, events)
            self._store, self._unsaved = store, False
            self._save_state.clear()
            self._session.output_folder = folder
        self._output_folder = folder
        ensure_config_template(folder)
        if self._session is None:
            return
        if found:
            self.statusBar().showMessage(
                "This folder already has annotations for this block: showing those.", 10000
            )
        elif self._annotation.events():
            self._save()

    def _menu_add_event_type(self) -> None:
        name, ok = QtWidgets.QInputDialog.getText(
            self,
            "Add event type",
            "New event type name:",
        )
        if not ok:
            return
        name = name.strip()
        if not name:
            QtWidgets.QMessageBox.warning(
                self, "Add event type", "Name cannot be empty."
            )
            return
        if not self._config.add_event_type(name):
            QtWidgets.QMessageBox.warning(
                self,
                "Add event type",
                f'"{name}" already exists in the event type list.',
            )
            return
        save_config(self._config_path, self._config)
        self._annotation.reload_event_types(self._config.event_types, select=name)
        self.statusBar().showMessage(
            f'Added event type "{name}" and saved to {self._config_path.name}.',
            8000,
        )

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
        """Review keys act only with a review open; typed into a text field, they stay text."""
        w = QtWidgets.QApplication.focusWidget()
        if isinstance(w, QtWidgets.QLineEdit):
            w.insert(text)
            return
        if isinstance(w, QtWidgets.QAbstractSpinBox):
            w.findChild(QtWidgets.QLineEdit).insert(text)
            return
        if self._qc_review is not None:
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
        }

    def _setup_shortcuts(self) -> None:
        def bind(key, slot):
            sc = QtGui.QShortcut(QtGui.QKeySequence(key), self)
            sc.setContext(QtCore.Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(slot)

        for key, slot in self._video_keys().items():
            bind(key, slot)
        for field in self.centralWidget().findChildren(QtWidgets.QAbstractSpinBox):
            field.installEventFilter(self)
        bind("Left", self._step_back_one)
        bind("Right", self._step_forward_one)
        bind("Shift+Left", self._step_back_jump)
        bind("Shift+Right", self._step_forward_jump)
        bind(QtGui.QKeySequence.StandardKey.Undo, self._annotation.undo)
        for key, dec in DECISION_KEYS.items():
            bind(key, lambda k=key, d=dec: self._qc_key(k, lambda: self._qc_panel.decide(d)))
        bind(QtCore.Qt.Key.Key_K, lambda: self._qc_key("k", self._qc_panel.toggle_keypoints))
        bind(QtCore.Qt.Key.Key_Comma, lambda: self._qc_key(",", lambda: self._qc_panel.step(-1)))
        bind(QtCore.Qt.Key.Key_Period, lambda: self._qc_key(".", lambda: self._qc_panel.step(+1)))

    def _show_keyboard_help(self) -> None:
        jump = self._jump_step.value()
        text = f"""<h3>Block Annotator — keyboard shortcuts</h3>
<table>
<tr><td><b>Space</b></td><td>Play / pause (forward)</td></tr>
<tr><td><b>R</b></td><td>Reverse play / pause</td></tr>
<tr><td><b>Left / Right</b> (or <b>[ / ]</b>)</td><td>One frame back / forward</td></tr>
<tr><td><b>Shift+Left / Right</b> (or <b>{{ / }}</b>)</td>
<td>Jump {jump} frames (the number is set beside the speed)</td></tr>
<tr><td><b>M</b></td><td>Mark event (current type and range)</td></tr>
<tr><td><b>Ctrl+Z</b> (Cmd+Z on Mac)</td><td>Undo the last mark, edit or delete</td></tr>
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

    win = BlockAnnotatorWindow(output_folder, config_path, block_path, qc_review=args.qc_review)
    win.restore_window_size()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
