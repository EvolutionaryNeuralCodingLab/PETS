"""Block Annotator never loses annotations (the window itself, on a small made-up block)."""

import json

import pandas as pd
import pytest

pytest.importorskip("PyQt6")
from PyQt6 import QtCore, QtWidgets

from eye_tracking_system_tools.annotation.block_annotator import app as annotator_app
from eye_tracking_system_tools.annotation.block_annotator.app import BlockAnnotatorWindow
from eye_tracking_system_tools.annotation.event_explorer.catalog import (
    discover_annotation_files,
)
from eye_tracking_system_tools.annotation.shared.models import BlockSession


@pytest.fixture(scope="module")
def app():
    yield QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class _Boxes(list):
    answer = QtWidgets.QMessageBox.StandardButton.Cancel


@pytest.fixture
def boxes(monkeypatch):
    shown = _Boxes()
    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(
            QtWidgets.QMessageBox, name, staticmethod(lambda *a, **k: shown.append(a[1]))
        )

    def question(*a, **k):
        shown.append(a[1])
        return shown.answer

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", staticmethod(question))
    return shown


def make_block(root, num):
    block = root / "PV_1" / "2026_01_01" / f"block_{num}"
    (block / "analysis").mkdir(parents=True)
    n = 1000
    pd.DataFrame(
        {
            "Arena_TTL": [i * 200.0 for i in range(n)],
            "ms_axis": [i * 10.0 for i in range(n)],
            "Arena_frame": range(n),
            "L_eye_frame": [i + 5 for i in range(n)],
            "R_eye_frame": [i + 7 for i in range(n)],
        }
    ).to_csv(block / "analysis" / "final_sync_df.csv")
    return block


@pytest.fixture
def block(tmp_path):
    return make_block(tmp_path / "data", "001")


def load_without_recording(block_path, output_folder, config, **who):
    """The real loader needs Open Ephys files; only the sync table matters here."""
    df = pd.read_csv(block_path / "analysis" / "final_sync_df.csv", index_col=0)
    return BlockSession(
        **who, block_path=block_path, output_folder=output_folder, config=config,
        final_sync_df=df, ms_axis=df["ms_axis"].to_numpy(float), sample_rate_hz=20000.0,
        arena_videos=[], le_videos=[], re_videos=[],
    )


@pytest.fixture
def window(app, boxes, block, tmp_path, monkeypatch):
    monkeypatch.setattr(annotator_app, "load_block_session", load_without_recording)
    made = []

    def make(out="out", which=block):
        # own settings: a test never touches what the user chose in the real window
        settings = QtCore.QSettings(str(tmp_path / "view.ini"), QtCore.QSettings.Format.IniFormat)
        win = BlockAnnotatorWindow(tmp_path / out, None, which, settings=settings)
        made.append(win)
        return win

    yield make
    boxes.answer = QtWidgets.QMessageBox.StandardButton.Discard
    for win in made:
        win.close()


def mark(win, row):
    win._playback.set_index(row)
    win._annotation._btn_mark.click()


def on_disk(folder):
    files = list(folder.glob("*_annotations.json"))
    return json.loads(files[0].read_text())["events"] if files else None


def backups(folder):
    return [json.loads(p.read_text())["events"] for p in folder.glob("_superseded_*/*.json")]


def test_marks_are_on_disk_without_pressing_save(window, tmp_path):
    win = window()
    assert on_disk(tmp_path / "out") is None  # opening a block writes no annotations
    mark(win, 100)
    mark(win, 200)
    assert len(on_disk(tmp_path / "out")) == 2
    win.close()
    assert len(window()._annotation.events()) == 2


def test_close_keeps_a_note_that_was_not_entered(window, tmp_path):
    win = window()
    mark(win, 100)
    win._annotation._edit_note.setText("half typed")
    win.close()
    assert on_disk(tmp_path / "out")[0]["note"] == "half typed"


def test_switching_blocks_keeps_both(window, tmp_path):
    win = window()
    mark(win, 100)
    win._load_block_path(make_block(tmp_path / "data", "002"))
    assert win._annotation.events() == []
    win._annotation.undo()  # undo never brings events over from the other block
    assert win._annotation.events() == []
    win._load_block_path(tmp_path / "data/PV_1/2026_01_01/block_001")
    assert len(win._annotation.events()) == 1


def test_changing_folder_never_overwrites_what_is_there(window, tmp_path):
    first = window("b")
    for row in (100, 200, 300):
        mark(first, row)
    first.close()
    win = window("a")
    mark(win, 400)
    win._change_output_folder(tmp_path / "b")
    assert len(win._annotation.events()) == 3
    mark(win, 500)
    assert len(on_disk(tmp_path / "b")) == 4
    assert [len(b) for b in backups(tmp_path / "b")] == [3]
    assert len(on_disk(tmp_path / "a")) == 1


def test_changing_to_an_empty_folder_takes_the_events_along(window, tmp_path):
    win = window("a")
    mark(win, 400)
    win._change_output_folder(tmp_path / "new")
    assert len(on_disk(tmp_path / "new")) == len(on_disk(tmp_path / "a")) == 1


def test_a_file_changed_by_another_window_is_kept(window, tmp_path):
    one, two = window(), window()
    mark(one, 100)
    mark(two, 200)
    assert len(backups(tmp_path / "out")) == 1
    found = discover_annotation_files(scan_dirs=[tmp_path / "out"])
    assert len(found) == 1  # Event Explorer does not count the copy


def test_only_one_copy_per_session(window, tmp_path):
    first = window()
    mark(first, 100)
    first.close()
    win = window()
    for row in (200, 300, 400):
        mark(win, row)
    assert [len(b) for b in backups(tmp_path / "out")] == [1]


def test_moving_an_event_moves_its_frames(window, tmp_path):
    win = window()
    mark(win, 100)
    panel = win._annotation
    panel._edit_start.setValue(panel._edit_start.value() + 5000)  # past the old end
    panel._apply_edit_to_selected()
    ev = panel.events()[0]
    assert (ev.timepoint_ms, ev.end_ms - ev.start_ms) == (6000.0, 200.0)
    assert (ev.row_index, ev.arena_frame, ev.l_eye_frame, ev.r_eye_frame) == (600, 600, 605, 607)
    assert on_disk(tmp_path / "out")[0]["l_eye_frame"] == 605


def test_moving_an_event_off_the_block_leaves_no_stale_frames(window):
    win = window()
    mark(win, 100)
    win._annotation._edit_end.setValue(-50_000)
    win._annotation._apply_edit_to_selected()
    ev = win._annotation.events()[0]
    assert ev.row_index is ev.l_eye_frame is ev.arena_frame is None


def test_looking_at_an_event_changes_nothing(window):
    win = window()
    mark(win, 100)
    ev = win._annotation.events()[0]
    ev.start_ms, ev.end_ms, ev.timepoint_ms = 900.12345, 1100.12345, 1000.12345
    win._annotation._on_row_changed(0)
    before = ev.to_dict()
    win._annotation._apply_edit_to_selected()
    assert win._annotation.events()[0].to_dict() == before


def test_undo_takes_back_delete_edit_and_mark(window, tmp_path):
    win = window()
    panel = win._annotation
    mark(win, 100)
    mark(win, 200)
    panel._btn_delete.click()
    assert len(on_disk(tmp_path / "out")) == 1
    panel._btn_undo.click()
    assert len(on_disk(tmp_path / "out")) == 2
    panel._edit_note.setText("x")
    panel._apply_edit_to_selected()
    panel.undo()
    assert [e.note for e in panel.events()] == ["", ""]
    panel.undo()
    panel.undo()
    assert panel.events() == [] and not panel._btn_undo.isEnabled()


def test_a_failed_save_is_shown_and_stops_the_close(window, boxes, monkeypatch):
    win = window()

    def fail(events):
        raise OSError(5, "drive is gone")

    works = win._store.save
    monkeypatch.setattr(win._store, "save", fail)
    mark(win, 100)
    assert "NOT SAVED" in win._save_state.text()
    win.show()
    assert win.close() is False
    assert "Annotations are not saved" in boxes
    monkeypatch.setattr(win._store, "save", works)
    # the drive is back: the same close now saves
    assert win._save() and win._save_state.text() == "Saved"


def test_a_broken_file_is_left_alone(window, boxes, tmp_path):
    win = window()
    mark(win, 100)
    win.close()
    path = next((tmp_path / "out").glob("*_annotations.json"))
    path.write_text("{ broken")
    again = window()
    assert "Annotations" in boxes and again._session is None
    assert path.read_text() == "{ broken"
