"""Block Annotator: detectors, timeline, marking by keyboard, suggestions and what is saved."""

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("PyQt6")
from PyQt6 import QtCore, QtGui, QtTest, QtWidgets
from test_block_annotator_window import app, data, no_boxes, press, window  # noqa: F401 - fixtures

from eye_tracking_system_tools.annotation.block_annotator import app as annotator_app
from eye_tracking_system_tools.annotation.block_annotator import detect
from eye_tracking_system_tools.annotation.block_annotator.annotation_panel import REJECTED
from eye_tracking_system_tools.annotation.block_annotator.config_io import load_config, save_config
from eye_tracking_system_tools.annotation.block_annotator.detect import (
    BlockSignals,
    DetectSettings,
    Suggestion,
    Touch,
    Trial,
)
from eye_tracking_system_tools.annotation.block_annotator.dialogs import (
    EventTypesDialog,
    SuggestionSettingsDialog,
)
from eye_tracking_system_tools.annotation.block_annotator.saccade_times import NO_ANGLES, SaccadeCount
from eye_tracking_system_tools.annotation.block_annotator.timeline import Lane, Mark, Timeline
from eye_tracking_system_tools.annotation.shared.models import (
    DEFAULT_EVENT_TYPES,
    AnnotationEvent,
    AnnotatorConfig,
)

Key = QtCore.Qt.Key


def signals():
    """3 s at 100 Hz: a bug at 500 ms, the head moves at 1000, touches at 1500 (hit) and 2600."""
    ms = np.arange(300) * 10.0
    head = np.zeros(300)
    head[100:140] = 80
    head[250:290] = 80  # after the trial
    left, right = np.zeros(300, bool), np.zeros(300, bool)
    left[200:220] = True  # 2000 to 2200
    right[210:240] = True  # 2100 to 2400
    left[280:283] = True  # 30 ms: too short
    return BlockSignals(
        trials=[Trial(1, 500.0, 1800.0, "trial 1")],
        touches=[Touch(1500.0, 1, True), Touch(2600.0, 1, False)],
        lost={"left": (ms, left), "right": (ms, right)},
        head=(ms, head),
        saccades_ms=np.array([100.0, 900.0]),
    )


@pytest.fixture
def quiet(monkeypatch):
    """The window reads these signals instead of the block's."""
    box = {"signals": signals()}
    monkeypatch.setattr(detect, "read_signals", lambda path: box["signals"])
    monkeypatch.setattr(SaccadeCount, "run", lambda self: (box["signals"].saccades_ms, ""))
    return box


@pytest.fixture
def ready(window, quiet, app):  # noqa: F811
    def make(num="001"):
        win = window(num)
        settle(win, app)
        return win

    return make


def settle(win, app):  # noqa: F811
    win._reader.wait()
    app.processEvents()
    assert win._signals is not None


def files(win):
    ann = json.loads(win._store.path.read_text())["events"] if win._store.path.exists() else []
    path = win._suggestion_store.path
    return ann, json.loads(path.read_text()) if path.exists() else None


def pick(win, detector, n=0):
    found = [s for s in win._annotation.open_suggestions() if s.detector == detector]
    assert win._annotation.select(("suggestion", found[n].key))
    return found[n]


# ---------------------------------------------------------------- detectors

def test_spans_shortest_and_joining():
    ms = np.arange(100) * 10.0
    on = np.zeros(100, bool)
    on[10:20] = on[25:35] = on[60:62] = True
    assert detect.spans(ms, on, 100, 0) == [(100, 200), (250, 350)]  # the last sample counts whole
    assert detect.spans(ms, on, 100, 51) == [(100, 350)]
    assert detect.spans(ms, on, 101, 51) == []
    assert detect.spans(ms, np.zeros(100, bool), 0, 0) == []


def test_a_span_does_not_cross_missing_samples():
    ms = np.r_[np.arange(50) * 10.0, 20000 + np.arange(50) * 10.0]
    on = np.zeros(100, bool)
    on[40:60] = True
    assert detect.spans(ms, on, 0, 0) == [(400, 500), (20000, 20100)]


def test_what_is_suggested():
    got = [(s.detector, s.event_type, s.timepoint_ms, s.start_ms, s.end_ms)
           for s in detect.suggest(signals(), DetectSettings(), 100)]
    assert got == [
        (detect.DETECTION, "Prey detection", 1000, 900, 1100),
        (detect.TOUCH, "Screen strike", 1500, 1400, 1600),
        (detect.PUPIL, "", 2200, 2000, 2400),
        (detect.TOUCH, "Screen strike", 2600, 2500, 2700),
    ]


def test_settings_change_the_suggestions():
    def of(detector, **kw):
        return [s for s in detect.suggest(signals(), replace(DetectSettings(), **kw), 100)
                if s.detector == detector]

    assert [(s.start_ms, s.end_ms) for s in of(detect.PUPIL, pupil_eyes="both")] == [(2100, 2200)]
    assert len(of(detect.PUPIL, pupil_min_ms=20)) == 2
    assert not of(detect.DETECTION, detection_max_ms=400)
    assert not of(detect.DETECTION, head_speed=100)
    assert [s.start_ms for s in of(detect.HEAD, head_review=True)] == [2500]


def test_no_detection_after_the_strike():
    s = signals()
    s.touches = [Touch(900.0, 1, True)]
    assert not [x for x in detect.suggest(s, DetectSettings(), 100) if x.detector == detect.DETECTION]


def test_a_decision_holds_when_the_limits_change():
    found = detect.suggest(signals(), DetectSettings(), 100)
    pupil = next(s for s in found if s.detector == detect.PUPIL)
    decided = [(pupil.detector, pupil.start_ms, pupil.end_ms)]
    wider = detect.suggest(signals(), DetectSettings(pupil_min_ms=250), 100)
    assert [s.detector for s in detect.still_open(wider, decided)].count(detect.PUPIL) == 0
    # much more time than was decided on is a new question
    assert detect.still_open([replace(pupil, start_ms=0, found=None)], decided)


def test_settings_from_a_damaged_file():
    s = DetectSettings.from_dict({"head_speed": "fast", "pupil_min_ms": 50, "pupil_eyes": "third", "new": 1})
    assert s == DetectSettings(pupil_min_ms=50)


def test_a_block_with_nothing_says_why(tmp_path):
    s = detect.read_signals(tmp_path / "PV_1" / "2026_01_01" / "block_001")
    assert set(s.missing) == {"left pupil", "right pupil", "trials", "head"}
    assert detect.suggest(s, DetectSettings(), 100) == []


def test_saccades_are_counted_in_their_own_process(tmp_path):
    assert SaccadeCount(tmp_path / "PV_1" / "2026_01_01" / "block_001").run() == (None, NO_ANGLES)
    block = tmp_path / "PV_1" / "2026_01_01" / "block_002"
    (block / "analysis").mkdir(parents=True)
    angle = np.zeros(300)
    angle[100:] = 10.0  # one movement of both eyes
    for side in ("left", "right"):
        pd.DataFrame({
            "OE_timestamp": np.arange(300) * 333.4, "ms_axis": np.arange(300) * 16.67, "eye_frame": np.arange(300), "center_x": 30 + angle,
            "center_y": 24.0, "phi": 0.0, "width": 4.0, "height": 9.0, "major_ax": 9.0,
            "k_phi": angle + np.r_[np.zeros(99), -5.0, np.zeros(200)] * -1, "k_theta": 0.0,
        }).to_csv(block / "analysis" / f"{side}_eye_data_raw_verified.csv")
    times, why = SaccadeCount(block).run()
    assert why == "" and len(times) == 1 and abs(times[0] - 99 * 16.67) < 40


def test_a_stopped_count_ends_at_once(tmp_path):
    count = SaccadeCount(tmp_path)
    count.stop()
    assert count.run()[0] is None


# ---------------------------------------------------------------- the timeline

@pytest.fixture
def timeline(app):  # noqa: F811
    t = Timeline()
    t.resize(900, 100)
    t.set_range(0, 100_000)
    t.set_lanes([Lane("Events", [Mark(20_000, 21_000, "#ff0000", id="a"), Mark(50_000, 50_000, "#00ff00", id="b")]),
                 Lane("Trials", [Mark(10_000, 60_000, "#0000ff")])])
    t.show()
    app.processEvents()
    yield t
    t.close()


def at(t, ms, lane):
    return QtCore.QPoint(int(t.x_of(ms)), t._lane_top(lane) + 8)


def test_click_jumps_and_drag_scrubs(timeline):
    seen = []
    timeline.seek.connect(seen.append)
    QtTest.QTest.mousePress(timeline, QtCore.Qt.MouseButton.LeftButton, pos=at(timeline, 30_000, 1))
    QtTest.QTest.mouseMove(timeline, at(timeline, 40_000, 1))
    QtTest.QTest.mouseRelease(timeline, QtCore.Qt.MouseButton.LeftButton, pos=at(timeline, 40_000, 1))
    QtTest.QTest.mouseMove(timeline, at(timeline, 70_000, 1))
    assert np.allclose(seen, [30_000, 40_000], atol=150)


def test_click_on_a_mark_picks_it(timeline):
    picked, seen = [], []
    timeline.mark_clicked.connect(picked.append)
    timeline.seek.connect(seen.append)
    for ms in (20_500, 50_000):
        QtTest.QTest.mouseClick(timeline, QtCore.Qt.MouseButton.LeftButton, pos=at(timeline, ms, 0))
    assert picked == ["a", "b"] and not seen


def test_zoom_keeps_the_moment_under_the_mouse(timeline):
    x = timeline.x_of(30_000)
    timeline.zoom(0.1, 30_000)
    assert timeline.zoomed and abs(timeline.x_of(30_000) - x) < 1e-6
    assert timeline.view[1] - timeline.view[0] == pytest.approx(10_000)
    timeline.pan(1e9)
    assert timeline.view[1] == 100_000
    timeline.zoom(1e-9, 99_999)
    assert timeline.view[1] - timeline.view[0] == pytest.approx(500)
    timeline.zoom(1e9, 99_999)
    assert not timeline.zoomed


def test_scroll_zooms_and_the_name_column_shows_all(timeline):
    where = QtCore.QPointF(at(timeline, 30_000, 0))
    timeline.wheelEvent(QtGui.QWheelEvent(
        where, where, QtCore.QPoint(), QtCore.QPoint(0, 240), QtCore.Qt.MouseButton.NoButton,
        QtCore.Qt.KeyboardModifier.NoModifier, QtCore.Qt.ScrollPhase.NoScrollPhase, False))
    assert timeline.zoomed
    QtTest.QTest.mouseClick(timeline, QtCore.Qt.MouseButton.LeftButton, pos=QtCore.QPoint(60, 6))
    assert not timeline.zoomed


def test_the_view_follows_the_moment(timeline):
    timeline.zoom(0.1, 30_000)
    timeline.set_ms(70_000)
    a, b = timeline.view
    assert a < 70_000 < b and b - a == pytest.approx(10_000)


def test_the_lanes_of_a_block(ready):
    win = ready()
    names = [lane.name for lane in win._timeline._lanes]
    assert names == ["Events", "To review", "Trials and touches", "Left pupil lost", "Right pupil lost",
                     "Head moves", "Saccade rate (uncorrected)"]


def test_a_missing_lane_is_explained(window, quiet, app):  # noqa: F811
    quiet["signals"] = BlockSignals(missing={"trials": "no arena log", "head": "no head sensor file"})
    win = window()
    settle(win, app)
    assert "no arena log" in win._timeline._note and "head moves" in win._timeline._note
    assert [lane.name for lane in win._timeline._lanes] == ["Events"]


def test_signals_of_the_block_before_are_not_used(window, quiet, app, data, monkeypatch):  # noqa: F811
    import threading

    gate = threading.Event()

    def slow(path):
        if path.name == "block_001":
            gate.wait(5)
            return signals()
        return BlockSignals(missing={"trials": "second block"})

    monkeypatch.setattr(detect, "read_signals", slow)
    win = window("001")
    assert "Reading" in win._timeline._note
    first = win._reader
    win._load_block_path(data["002"])
    settle(win, app)
    gate.set()
    first.wait()
    app.processEvents()
    assert not win._annotation.open_suggestions() and "second block" in win._timeline._note


# ---------------------------------------------------------------- marking

def test_number_keys_mark_their_type(ready):
    win = ready()
    win._playback.set_index(100)
    press(win, Key.Key_4)
    win._playback.set_index(50)
    press(win, Key.Key_1)
    assert [(e.event_type, e.timepoint_ms, e.source) for e in win._annotation.events()] == [
        ("Blink", 1000, "by hand"), ("Screen strike", 500, "by hand")]
    press(win, Key.Key_9)
    assert len(win._annotation.events()) == 2
    order = [t.timepoint_ms for _, t in win._annotation.shown_items()]
    assert order == sorted(order)


def test_retype_and_edges_by_key(ready):
    win = ready()
    win._playback.set_index(100)
    press(win, Key.Key_4)
    press(win, Key.Key_T)
    press(win, Key.Key_5)
    ev = win._annotation.events()[0]
    assert len(win._annotation.events()) == 1 and ev.event_type == "Noise"
    win._playback.set_index(92)
    press(win, Key.Key_I)
    win._playback.set_index(120)
    press(win, Key.Key_O)
    ev = win._annotation.events()[0]
    assert (ev.start_ms, ev.end_ms, ev.timepoint_ms) == (920, 1200, 1060)
    assert ev.row_index == ev.l_eye_frame == 106
    press(win, Key.Key_T)
    press(win, Key.Key_Escape)
    press(win, Key.Key_1)  # a mark again, not a change of type
    assert len(win._annotation.events()) == 2


def test_numbers_typed_in_a_field_are_text(ready):
    win = ready()
    win._playback.set_index(100)
    press(win, Key.Key_4)
    note = win._annotation._edit_note
    note.setFocus()
    QtTest.QTest.keyClicks(note, "1 ax nlt5")
    assert note.text() == "1 ax nlt5" and len(win._annotation.events()) == 1
    spin = win._jump_step
    spin.setFocus()
    spin.selectAll()
    QtTest.QTest.keyClicks(QtWidgets.QApplication.focusWidget(), "25")
    assert spin.value() == 25 and len(win._annotation.events()) == 1


def test_letters_leave_a_number_field(ready):
    win = ready()
    win._playback.set_index(100)
    press(win, Key.Key_4)
    win._speed.setFocus()
    press(QtWidgets.QApplication.focusWidget(), Key.Key_T)
    press(QtWidgets.QApplication.focusWidget(), Key.Key_5)
    assert win._annotation.events()[0].event_type == "Noise" and win._speed.value() == 1.0


def test_next_and_previous(ready):
    win = ready()
    win._playback.set_index(0)
    seen = []
    for _ in range(5):
        press(win, Key.Key_N)
        seen.append(win._annotation.selected().timepoint_ms)
    assert seen == [1000, 1500, 2200, 2600, 2600]
    press(win, Key.Key_P)
    assert win._annotation.selected().timepoint_ms == 2200 and win._playback.index == 220
    win._playback.set_index(110)
    press(win, Key.Key_P)
    assert win._annotation.selected().timepoint_ms == 1000


def test_loop_plays_slowly_around_the_event_and_gives_the_speed_back(ready):
    win = ready()
    win._speed.setValue(2.0)
    pick(win, detect.TOUCH)
    press(win, Key.Key_L)
    assert win._playback.playing and win._speed.value() == 0.25
    assert win._loop == (90, 210) and win._playback.index == 90
    win._playback.set_index(211)
    assert win._playback.index == 90 and win._playback.playing
    press(win, Key.Key_L)
    assert not win._playback.playing and win._loop is None and win._speed.value() == 2.0
    press(win, Key.Key_L)
    press(win, Key.Key_Right)
    assert win._loop is None and win._speed.value() == 2.0 and not win._btn_loop.isChecked()


# ---------------------------------------------------------------- suggestions

def test_looking_at_suggestions_writes_nothing(ready):
    win = ready()
    press(win, Key.Key_N)
    press(win, Key.Key_N)
    assert files(win) == ([], None)


def test_accept_and_reject_by_key(ready):
    win = ready()
    pick(win, detect.TOUCH)
    press(win, Key.Key_A)
    assert win._annotation.selected().detector == detect.PUPIL  # on to the next one
    press(win, Key.Key_A)
    assert len(win._annotation.events()) == 1  # a lost pupil needs a type first
    press(win, Key.Key_4)
    assert win._annotation.selected().timepoint_ms == 2600
    press(win, Key.Key_X)
    events, record = files(win)
    assert [(e["event_type"], e["source"]) for e in events] == [
        ("Screen strike", detect.TOUCH), ("Blink", detect.PUPIL)]
    assert events[0]["note"] == "trial 1, hit" and events[0]["l_eye_frame"] == 150
    assert events[1]["detector"]["settings"] == {
        "pupil_min_ms": 100, "pupil_join_ms": 100, "pupil_eyes": "either"}
    assert events[1]["detector"]["decision"] == "accepted" and events[1]["detector"]["decided_at"]
    assert [s["status"] for s in record["kept"]] == ["rejected"]
    assert len(record["accepted"]) == 2 and len(record["to_review"]) == 1


def test_undo_takes_back_decisions(ready):
    win = ready()
    before = [s.key for s in win._annotation.open_suggestions()]
    pick(win, detect.TOUCH)
    press(win, Key.Key_A)
    press(win, Key.Key_X)
    assert len(win._annotation.open_suggestions()) == 2
    win._annotation.undo()
    assert win._annotation.selected().detector == detect.PUPIL
    win._annotation.undo()
    assert [s.key for s in win._annotation.open_suggestions()] == before
    assert files(win)[0] == [] and files(win)[1]["kept"] == []


def test_decisions_are_there_the_next_time(ready):
    win = ready()
    pick(win, detect.TOUCH)
    press(win, Key.Key_A)
    press(win, Key.Key_X)
    left = [s.key for s in win._annotation.open_suggestions()]
    win.close()
    again = ready()
    assert [s.key for s in again._annotation.open_suggestions()] == left
    assert [e.source for e in again._annotation.events()] == [detect.TOUCH]
    again._annotation._show.setCurrentText(REJECTED)
    (item, rejected), = again._annotation.shown_items()
    assert rejected.detector == detect.PUPIL and again._annotation.select(item)
    press(again, Key.Key_A)
    press(again, Key.Key_4)
    assert len(again._annotation.events()) == 2 and not again._annotation._kept


def test_deleting_an_accepted_event_asks_again(ready):
    win = ready()
    s = pick(win, detect.TOUCH)
    press(win, Key.Key_A)
    win._annotation.select(("event", win._annotation.events()[0].id))
    win._annotation._btn_delete.click()
    assert s.key in [x.key for x in win._annotation.open_suggestions()]


def test_moved_suggestion_keeps_its_measured_moment(ready):
    win = ready()
    pick(win, detect.TOUCH)
    win._playback.set_index(130)
    press(win, Key.Key_I)
    press(win, Key.Key_A)
    ev = win._annotation.events()[0]
    assert (ev.start_ms, ev.timepoint_ms, ev.end_ms) == (1300, 1500, 1600)
    assert ev.detector["found"] == [1500, 1400, 1600]
    win._annotation.select(("event", ev.id))
    win._playback.set_index(170)
    press(win, Key.Key_O)
    assert win._annotation.events()[0].timepoint_ms == 1500


def test_an_event_marked_by_hand_is_not_suggested_again(ready):
    win = ready()
    win._playback.set_index(151)
    press(win, Key.Key_1)
    assert [s.timepoint_ms for s in win._annotation.open_suggestions() if s.detector == detect.TOUCH] == [2600]


def test_new_limits_leave_decisions_alone(ready):
    win = ready()
    pick(win, detect.PUPIL)
    press(win, Key.Key_X)
    win._change_suggestions(DetectSettings(pupil_min_ms=20, touch_type="Prey capture"), 50.0)
    opened = win._annotation.open_suggestions()
    assert [s.start_ms for s in opened if s.detector == detect.PUPIL] == [2800]
    touch = next(s for s in opened if s.detector == detect.TOUCH)
    assert (touch.event_type, touch.end_ms - touch.start_ms) == ("Prey capture", 100)
    saved = load_config(None, win._output_folder)
    assert saved.suggestions["pupil_min_ms"] == 20 and saved.default_range_half_width_ms == 50


def test_filters(ready):
    win = ready()
    panel = win._annotation
    pick(win, detect.TOUCH)
    press(win, Key.Key_A)
    panel._show_source.setCurrentText(detect.TOUCH)
    assert [t.timepoint_ms for _, t in panel.shown_items()] == [1500, 2600]
    panel._show.setCurrentText("To review")
    assert [t.timepoint_ms for _, t in panel.shown_items()] == [2600]
    panel._show_type.setCurrentText("Blink")
    assert panel.shown_items() == []
    win._playback.set_index(10)
    press(win, Key.Key_4)  # a new event is always shown
    assert panel.selected().timepoint_ms == 100 and len(panel.shown_items()) > 1


def test_failed_save_of_a_decision_is_shown(ready, monkeypatch):
    win = ready()
    pick(win, detect.TOUCH)
    monkeypatch.setattr(type(win._suggestion_store), "_write",
                        lambda self, content: (_ for _ in ()).throw(OSError("drive is gone")))
    press(win, Key.Key_A)
    assert "NOT SAVED" in win._save_state.text() and win._unsaved
    monkeypatch.undo()
    assert win._save()


def test_unreadable_decisions_stop_the_block_from_opening(ready, data):  # noqa: F811
    win = ready()
    pick(win, detect.TOUCH)
    press(win, Key.Key_X)
    path = win._suggestion_store.path
    win.close()
    path.write_text("{broken")
    settings = QtCore.QSettings(str(path.parent / "x.ini"), QtCore.QSettings.Format.IniFormat)
    other = annotator_app.BlockAnnotatorWindow(path.parent, None, data["001"], settings=settings)
    assert other._session is None and path.read_text() == "{broken"
    other.close()


def test_old_annotation_files_load_as_marked_by_hand():
    ev = AnnotationEvent.from_dict({"event_type": "saccade", "timepoint_ms": 1, "start_ms": 0, "end_ms": 2})
    assert ev.source == "by hand" and ev.detector is None


def test_suggestion_survives_its_file():
    s = detect.suggest(signals(), DetectSettings(), 100)[0].changed(start_ms=950.0)
    back = Suggestion.from_dict(json.loads(json.dumps(s.to_dict())))
    assert back == s and back.key == s.key


def test_open_at_an_event(window, quiet, app, data, tmp_path):  # noqa: F811
    win = window()
    win._playback.set_index(200)
    press(win, Key.Key_4)
    ident = win._annotation.events()[0].id
    win.close()
    settings = QtCore.QSettings(str(tmp_path / "v.ini"), QtCore.QSettings.Format.IniFormat)
    other = annotator_app.BlockAnnotatorWindow(
        tmp_path / "out", None, data["001"], settings=settings, event_id=ident)
    assert other._playback.index == 200 and other._annotation.selected().id == ident
    other.close()


# ---------------------------------------------------------------- types and settings

def test_new_folders_get_the_new_types_and_old_ones_keep_theirs(tmp_path):
    assert load_config(None, tmp_path / "new").event_types == list(DEFAULT_EVENT_TYPES)
    old = tmp_path / "old"
    old.mkdir()
    (old / "annotator_config.yaml").write_text("event_types: [saccade, strike]\nlab: ours\n")
    config = load_config(None, old)
    assert config.event_types == ["saccade", "strike"]
    save_config(old / "annotator_config.yaml", config)
    assert "lab: ours" in (old / "annotator_config.yaml").read_text()
    assert AnnotatorConfig.from_dict({}).event_types[0] == "saccade"


def test_event_types_dialog(app):  # noqa: F811
    d = EventTypesDialog(["saccade", "Blink", "Noise"])
    d._list.item(0).setText("Saccade")
    d._list.setCurrentRow(2)
    d._move(-1)
    d._append("Yawn", None)
    assert d.event_types() == ["Saccade", "Noise", "Blink", "Yawn"]
    assert d.renamed() == {"saccade": "Saccade"}
    d._append("noise", None)
    d._accept()
    assert d.result() != d.DialogCode.Accepted and "same name" in d._problem.text()
    d._defaults()
    assert d.event_types() == list(DEFAULT_EVENT_TYPES) and d.renamed() == {}


@pytest.mark.parametrize("yes", [True, False])
def test_renaming_a_type(ready, monkeypatch, yes):
    win = ready()
    win._playback.set_index(10)
    press(win, Key.Key_1)
    button = QtWidgets.QMessageBox.StandardButton
    monkeypatch.setattr(QtWidgets.QMessageBox, "question",
                        staticmethod(lambda *a, **k: button.Yes if yes else button.No))
    win._change_event_types(["Strike", "Blink"], {"Screen strike": "Strike"})
    assert win._annotation.events()[0].event_type == ("Strike" if yes else "Screen strike")
    assert {s.event_type for s in win._annotation.open_suggestions() if s.detector == detect.TOUCH} == {"Strike"}
    assert load_config(None, win._output_folder).event_types == ["Strike", "Blink"]


def test_settings_window_counts_and_applies(ready):
    win = ready()
    win._menu_suggestions()
    dialog = win._settings_dialog
    assert "<b>2</b>" in dialog._counts[detect.TOUCH].text()
    assert "<b>1</b>" in dialog._counts[detect.PUPIL].text()
    dialog._fields["pupil_min_ms"].setValue(20)
    QtTest.QTest.qWait(250)
    assert "<b>2</b>" in dialog._counts[detect.PUPIL].text()
    assert win._detect.pupil_min_ms == 20
    dialog._show_values(DetectSettings(), 100.0)
    dialog.close()  # a change made just before closing counts
    assert win._detect == DetectSettings()


def test_settings_window_before_the_block_is_read(app):  # noqa: F811
    dialog = SuggestionSettingsDialog(None, DetectSettings(), 100.0, ["Blink"])
    assert "reading" in dialog._counts[detect.TOUCH].text()
    assert dialog.values() == (DetectSettings(), 100.0)
    dialog.set_signals(BlockSignals(missing={"trials": "no arena log", "head": "no head sensor file"}))
    assert dialog._counts[detect.DETECTION].text() == "no arena log"


def test_another_output_folder_has_its_own_types_and_decisions(ready, tmp_path):
    win = ready()
    other = tmp_path / "other"
    other.mkdir()
    (other / "annotator_config.yaml").write_text("event_types: [jump]\n")
    pick(win, detect.TOUCH)
    press(win, Key.Key_X)
    first = win._suggestion_store.path.read_bytes()
    win._change_output_folder(other)
    assert win._config.event_types == ["jump"]
    assert (other / win._suggestion_store.path.name).exists()  # the decisions went along
    win._change_output_folder(tmp_path / "third")
    assert load_config(None, tmp_path / "third").event_types == ["jump"]
    win._change_output_folder(tmp_path / "out")
    assert win._suggestion_store.path.read_bytes() == first
    assert win._config.event_types == list(DEFAULT_EVENT_TYPES)
    assert len(win._annotation._kept) == 1


def test_position_review_keeps_its_number_keys(ready):
    win = ready()
    decided = []

    class Review:
        eye, n = "left", 1

        def counts(self):
            return {"pending": 1}

    win._qc_review = Review()
    win._qc_panel.decide = decided.append
    press(win, Key.Key_1)
    press(win, Key.Key_7)
    assert decided == ["original"] and win._annotation.events() == []
    win._qc_review = None
