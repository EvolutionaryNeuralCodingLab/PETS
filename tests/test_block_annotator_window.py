"""Block Annotator's window: eyes above the arena, Swap eyes, the View menu, live eye plots, keys."""

import json

import cv2
import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PyQt6")
from PyQt6 import QtCore, QtTest, QtWidgets

from eye_tracking_system_tools.annotation.block_annotator import app as annotator_app
from eye_tracking_system_tools.annotation.block_annotator.app import BlockAnnotatorWindow
from eye_tracking_system_tools.annotation.block_annotator.eye_plots import steady_range
from eye_tracking_system_tools.annotation.block_annotator.eye_traces import (
    load_eye_traces,
    trace_from_table,
)
from eye_tracking_system_tools.annotation.block_annotator.timefmt import format_time
from eye_tracking_system_tools.annotation.shared.models import BlockSession
from eye_tracking_system_tools.annotation.shared.video_widget import VideoPanel
from eye_tracking_system_tools.preprocessing import eye_position_qc as qc

Key = QtCore.Qt.Key
N = 300


@pytest.fixture(scope="module")
def app():
    yield QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def no_boxes(monkeypatch):
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(QtWidgets.QMessageBox, name, staticmethod(lambda *a, **k: None))


def write_video(path, shade):
    """Every frame is ``shade`` on its left half and black on its right half."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 60, (64, 48))
    assert out.isOpened()
    frame = np.zeros((48, 64, 3), np.uint8)
    frame[:, :32] = shade
    for _ in range(N):
        out.write(frame)
    out.release()
    return path


def eye_table(offset, angles=True):
    df = pd.DataFrame(
        {
            "ms_axis": np.arange(N) * 10.0,
            "eye_frame": np.arange(N),
            "center_x": 32.0,
            "center_y": 24.0,
            "phi": 0.0,
            "width": 4.0,
            "height": 9.0,
        }
    )
    if angles:
        df["k_phi"] = np.arange(N) + offset
        df["k_theta"] = -np.arange(N) - offset
    return df


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = tmp_path_factory.mktemp("data")
    blocks = {}
    for num, angles in (("001", True), ("002", False)):
        block = root / "PV_1" / "2026_01_01" / f"block_{num}"
        (block / "analysis").mkdir(parents=True)
        pd.DataFrame(
            {
                "Arena_TTL": np.arange(N) * 200.0,
                "ms_axis": np.arange(N) * 10.0,
                "Arena_frame": np.arange(N),
                "L_eye_frame": np.arange(N),
                "R_eye_frame": np.arange(N),
            }
        ).to_csv(block / "analysis" / "final_sync_df.csv")
        for side, offset in (("left", 0), ("right", 1000)):
            eye_table(offset, angles).to_csv(block / "analysis" / f"{side}_eye_data.csv")
        blocks[num] = block
    # only the first block has videos
    for name, shade in (("top", 90), ("side", 120), ("left", 200), ("right", 250)):
        write_video(blocks["001"] / f"{name}.mp4", shade)
    return blocks


def load_without_recording(block_path, output_folder, config, **who):
    analysis = block_path / "analysis"
    df = pd.read_csv(analysis / "final_sync_df.csv", index_col=0)

    def videos(*names):
        return [p for p in (block_path / f"{n}.mp4" for n in names) if p.exists()]

    return BlockSession(
        **who, block_path=block_path, output_folder=output_folder, config=config,
        final_sync_df=df, ms_axis=df["ms_axis"].to_numpy(float), sample_rate_hz=20000.0,
        arena_videos=videos("top", "side"), le_videos=videos("left"), re_videos=videos("right"),
        le_ellipse_df=pd.read_csv(analysis / "left_eye_data.csv"),
        re_ellipse_df=pd.read_csv(analysis / "right_eye_data.csv"),
    )


@pytest.fixture
def window(app, data, tmp_path, monkeypatch):
    monkeypatch.setattr(annotator_app, "load_block_session", load_without_recording)
    made = []

    def make(num="001"):
        settings = QtCore.QSettings(str(tmp_path / "view.ini"), QtCore.QSettings.Format.IniFormat)
        win = BlockAnnotatorWindow(tmp_path / "out", None, data[num], settings=settings)
        win.resize(1280, 900)
        win.show()
        win.activateWindow()
        QtTest.QTest.qWaitForWindowActive(win, 2000)
        app.processEvents()
        made.append(win)
        return win

    yield make
    for win in made:
        win.close()


def where(widget):
    """Centre of a widget on the screen."""
    p = widget.mapToGlobal(widget.rect().center())
    return p.x(), p.y()


def shades(panel):
    """Mean brightness of the left and right half of the picture shown."""
    img = panel._label.pixmap().toImage().convertToFormat(panel._label.pixmap().toImage().Format.Format_Grayscale8)
    w, h = img.width(), img.height()
    at = [img.pixelColor(int(w * f), h // 4).red() for f in (0.2, 0.8)]
    return at


# ---------------------------------------------------------------- where things are

def test_eyes_are_above_the_arena_left_on_the_left(window):
    v = window()._videos
    (lx, ly), (rx, ry), (_, ay) = where(v.left._label), where(v.right._label), where(v.arena._label)
    assert lx < rx and abs(ly - ry) <= 1 and ly < ay
    assert abs(v.left._label.width() - v.right._label.width()) <= 1


def test_swap_moves_the_pictures_and_not_the_data(window, app):
    win = window()
    v = win._videos
    left = shades(v.left)
    v.swap_button.click()
    app.processEvents()
    assert where(v.left._label)[0] > where(v.right._label)[0]
    assert shades(v.left) == left and v.left._title.text() == "Left eye"
    assert win._view.is_on("swap_eyes")
    win._annotation._btn_mark.click()
    ev = win._annotation.events()[0]
    assert ev.l_eye_frame == ev.r_eye_frame == win._playback.index
    v.swap_button.click()
    app.processEvents()
    assert where(v.left._label)[0] < where(v.right._label)[0]


def test_the_choices_are_remembered(window, app):
    win = window()
    win._view.set_on("swap_eyes", True)
    win._view.set_on("tracked_pupil", True)
    win._view.set_on("eye_plots", False)
    win._view.set_value("eye_plot_half_ms", 250)
    win._videos.setSizes([600, 200])
    app.processEvents()
    sizes = win._videos.sizes()
    win.close()
    again = window()
    assert again._videos.swapped and again._videos.swap_button.isChecked()
    assert again._view.is_on("tracked_pupil") and again._left_panel._show_annotations
    assert again._eye_plots.isHidden() and again._eye_plots._half_ms == 250
    assert abs(again._videos.sizes()[0] - sizes[0]) <= 20
    again._view._reset()
    app.processEvents()
    assert not again._videos.swapped and not again._eye_plots.isHidden()
    assert again._videos.sizes()[0] < again._videos.sizes()[1]


def test_flips_and_tracked_pupil_act_on_the_right_eye_only_where_asked(window, app):
    win = window()
    # mirrored up-down unless the user says otherwise, and not sideways
    assert {k: win._view.is_on(k) for k in ("left_flip_v", "right_flip_v", "left_flip_h", "right_flip_h")} == {
        "left_flip_v": True, "right_flip_v": True, "left_flip_h": False, "right_flip_h": False}
    for panel in (win._left_panel, win._right_panel):
        assert shades(panel)[0] > shades(panel)[1]
        assert panel._flip_v and not panel._flip_h
    assert "+ is right" in win._eye_plots._plots["horizontal"].plotItem.titleLabel.text
    assert "+ is up" in win._eye_plots._plots["vertical"].plotItem.titleLabel.text
    win._view.set_on("right_flip_h", True)
    app.processEvents()
    plain, other = shades(win._left_panel), shades(win._right_panel)
    assert plain[0] > plain[1] and other[0] < other[1]
    title = win._eye_plots._plots["horizontal"].plotItem.titleLabel.text
    assert "right (left eye), left (right eye)" in title
    before = win._left_panel._label.pixmap().toImage()
    win._view.set_on("tracked_pupil", True)
    assert win._left_panel._label.pixmap().toImage() != before


def test_arena_camera_can_be_changed(window):
    win = window()
    assert [win._arena_combo.itemText(i) for i in range(2)] == ["top", "side"]
    top = shades(win._arena_panel)[0]
    win._arena_combo.setCurrentIndex(1)
    assert shades(win._arena_panel)[0] > top + 15


def test_videos_fill_the_space(window):
    label = window()._arena_panel._label
    shown = label.pixmap().deviceIndependentSize()
    assert shown.width() >= label.width() - 2 or shown.height() >= label.height() - 2


def test_a_block_without_videos_does_not_show_the_last_one(window, data, app):
    win = window()
    assert not win._left_panel._label.pixmap().isNull()
    win._load_block_path(data["002"])
    app.processEvents()
    assert all(p._label.pixmap().isNull() for p in win._videos.panels())
    assert win._arena_combo.count() == 0


def test_sharp_on_high_density_screens(app, tmp_path):
    panel = VideoPanel("x", compact=True)
    panel.devicePixelRatioF = lambda: 2.0
    panel.set_video(write_video(tmp_path / "v.mp4", 200))
    panel.resize(320, 260)
    panel._label.resize(320, 240)
    panel.show_frame(3)
    pix = panel._label.pixmap()
    assert pix.width() == 640 and pix.deviceIndependentSize().width() == 320


def test_other_guis_keep_their_video_panel(app, tmp_path):
    panel = VideoPanel("x")
    panel.set_video(write_video(tmp_path / "v.mp4", 200))
    panel._label.resize(320, 240)
    panel.show_frame(3, "frame 3")
    assert panel._label.pixmap().width() == 64  # never enlarged
    assert panel._info.text() == "frame 3" and not panel._info.isHidden()


def test_quality_returns_when_it_stops(window):
    win = window()
    win._playback.set_index(50)
    assert win._left_panel._fast_scale
    QtTest.QTest.qWait(annotator_app.SETTLE_MS + 150)
    assert not win._left_panel._fast_scale


def test_position_review_belongs_to_its_block(window, data, tmp_path, app):
    folder = tmp_path / "review"
    folder.mkdir()
    frames = pd.Index(np.arange(100, 140), name="eye_frame")
    fits = pd.DataFrame(
        {"center_x": 32.0, "center_y": 24.0, "width": 4.0, "height": 9.0, "phi": 0.0}, index=frames
    )
    jumps = pd.DataFrame({"start_frame": [110], "end_frame": [112], "action": ["flagged"],
                          "jump_px": [40.0], "min_points": [5]})
    qc.segment_table(jumps).to_csv(folder / "seg.csv", index=False)
    qc.bridge_segments(jumps, fits, pad=3).to_csv(folder / "corr.csv", index=False)
    (folder / "position_qc_left_review.json").write_text(json.dumps(
        {"block_path": str(data["001"]), "eye": "left", "frame_col": "L_eye_frame", "video": None,
         "segments": "seg.csv", "corrections": "corr.csv", "decisions": "dec.csv"}))
    win = window()
    win._view.set_on("tracked_pupil", True)
    win.open_qc_review(folder)
    assert win._qc_review is not None and not win._qc_dock.isHidden()
    # the reviewed eye shows only the two ellipses under review; the other eye keeps its own
    assert not win._left_panel._show_annotations and win._right_panel._show_annotations
    win._qc_panel.decide("remove")
    win._load_block_path(data["002"])
    assert win._qc_review is None and win._qc_dock.isHidden()
    assert win._left_panel._extra_overlays == [] and win._left_panel._show_annotations
    assert "remove" in (folder / "dec.csv").read_text()


# ---------------------------------------------------------------- live eye plots

def curve(win, quantity, side):
    return win._eye_plots._curves[quantity, side].getData()


def test_plots_follow_the_video(window):
    win = window()
    win._playback.set_index(150)
    t, y = curve(win, "horizontal", "left")
    assert y[np.argmin(np.abs(t))] == 150
    assert (t.min(), t.max()) == (-1.0, 1.0)
    assert curve(win, "vertical", "right")[1][100] == -1150
    assert np.allclose(curve(win, "pupil", "left")[1], 12.0)  # 2 * sqrt(4 * 9)
    win._view.set_value("eye_plot_half_ms", 250)
    assert curve(win, "horizontal", "left")[0].max() == 0.25


def test_before_kerr_only_the_pupil_is_plotted(window):
    plots = window("002")._eye_plots
    assert [q for q, p in plots._plots.items() if not p.isHidden()] == ["pupil"]
    assert "Kerr" in plots._message.text() and not plots._message.isHidden()


def test_missing_eye_files_are_no_error(data, tmp_path):
    session = load_without_recording(
        data["001"], tmp_path, None, animal_call="PV_1", experiment_date=None, block_num="001"
    )
    session.block_path = tmp_path
    session.le_ellipse_df = None
    traces = load_eye_traces(session)
    assert set(traces) == {"right"}
    assert trace_from_table(pd.DataFrame({"x": [1]})) is None


def test_steady_range_moves_only_when_it_must():
    first = steady_range(0, 10, 5)
    assert first[0] < 0 and first[1] > 10
    assert steady_range(1, 9, 5, first) == first
    assert steady_range(1, 20, 5, first)[1] > 20
    assert steady_range(0, 0.01, 5) == pytest.approx((-3.245, 3.255))  # noise stays small
    assert steady_range(5, 6, 5, (0, 100)) != (0, 100)


# ---------------------------------------------------------------- keys and time

def press(widget, key, modifier=QtCore.Qt.KeyboardModifier.NoModifier):
    QtTest.QTest.keyClick(widget, key, modifier)


def test_arrow_keys_step_and_jump(window):
    win = window()
    win._playback.set_index(100)
    shift = QtCore.Qt.KeyboardModifier.ShiftModifier
    press(win, Key.Key_Right)
    assert win._playback.index == 101
    press(win, Key.Key_Left)
    press(win, Key.Key_Left)
    assert win._playback.index == 99
    press(win, Key.Key_Right, shift)
    assert win._playback.index == 109
    press(win, Key.Key_Left, shift)
    assert win._playback.index == 99


def test_typing_stays_in_the_field_until_enter(window):
    win = window()
    win._playback.set_index(100)
    win._annotation._btn_mark.click()
    note = win._annotation._edit_note
    note.setFocus()
    QtTest.QTest.keyClicks(note, "r m [")
    press(note, Key.Key_Left)
    assert note.text() == "r m [" and win._playback.index == 100
    assert len(win._annotation.events()) == 1 and not win._playback.playing
    press(note, Key.Key_Return)
    assert win._annotation.events()[0].note == "r m [" and not note.hasFocus()
    press(win.focusWidget(), Key.Key_Right)
    assert win._playback.index == 101


def test_marking_works_from_a_number_field(window):
    win = window()
    win._speed.setFocus()
    field = QtWidgets.QApplication.focusWidget()
    press(field, Key.Key_M)
    assert len(win._annotation.events()) == 1
    before = field.text()
    press(field, Key.Key_Space)
    assert win._playback.playing and field.text() == before


@pytest.mark.parametrize(
    "ms, decimals, text",
    [(0, 1, "0:00.0"), (116361.55, 1, "1:56.4"), (116361.55, 2, "1:56.36"), (59999.9, 1, "1:00.0"),
     (783160.75, 0, "13:03"), (-1500, 1, "-0:01.5"), (3_600_000, 0, "60:00")],
)
def test_format_time(ms, decimals, text):
    assert format_time(ms, decimals) == text


def test_time_and_frames_are_shown(window):
    win = window()
    win._playback.set_index(150)
    assert "0:01.50" in win._hud.text() and "1500.0 ms" in win._hud.text()
    assert "arena 150, left 150, right 150" in win._where.text()
