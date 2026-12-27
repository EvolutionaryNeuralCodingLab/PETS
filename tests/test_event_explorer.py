"""Tests for Event Explorer (no GUI)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eye_tracking_system_tools.annotation.event_explorer.catalog import (
    build_catalog,
    discover_annotation_files,
    load_events_from_file,
)
from eye_tracking_system_tools.annotation.shared.eye_csv_resolver import (
    detect_pupil_column,
    glob_eye_candidates,
    pick_newest_csv,
    pupil_values,
)
from eye_tracking_system_tools.annotation.event_explorer.snippet_extractor import (
    extract_eye_snippet,
)
from eye_tracking_system_tools.annotation.event_explorer.models import (
    BlockDataCache,
    ColumnMap,
    EventRecord,
)
from eye_tracking_system_tools.annotation.event_explorer.load_log import LoadLog


def test_catalog_load_sample_json(tmp_path):
    ann = tmp_path / "PV_106_2025_09_04_block_015_annotations.json"
    ann.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "animal_call": "PV_106",
                "experiment_date": "2025_09_04",
                "block_num": "015",
                "block_path": str(tmp_path / "block_015"),
                "events": [
                    {
                        "id": "a",
                        "event_type": "saccade",
                        "timepoint_ms": 100.0,
                        "start_ms": 0,
                        "end_ms": 200,
                        "l_eye_frame": 10,
                    },
                    {
                        "id": "b",
                        "event_type": "blink",
                        "timepoint_ms": 200.0,
                        "start_ms": 100,
                        "end_ms": 300,
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    records = load_events_from_file(ann)
    assert len(records) == 2
    assert records[0].event_type == "saccade"


def test_discover_scan_dir(tmp_path):
    sub = tmp_path / "out"
    sub.mkdir()
    f = sub / "x_annotations.json"
    f.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "animal_call": "A",
                "block_num": "001",
                "block_path": "/tmp",
                "events": [],
            }
        )
    )
    found = discover_annotation_files(scan_dirs=[tmp_path])
    assert f.resolve() in [p.resolve() for p in found]


def test_pick_newest_eye_csv(tmp_path):
    analysis = tmp_path / "analysis"
    analysis.mkdir()
    old = analysis / "left_eye_data_old.csv"
    new = analysis / "left_eye_data_new.csv"
    old.write_text("eye_frame,ms_axis,width,height\n0,0,1,1\n", encoding="utf-8")
    time.sleep(0.05)
    new.write_text("eye_frame,ms_axis,width,height\n0,0,2,2\n", encoding="utf-8")
    cands = glob_eye_candidates(analysis, "left")
    chosen = pick_newest_csv(cands)
    assert chosen == new


def test_snippet_frame_slice_synthetic():
    df = pd.DataFrame(
        {
            "eye_frame": np.arange(100),
            "ms_axis": np.arange(100) * 10.0,
            "width": np.ones(100) * 2.0,
            "height": np.ones(100) * 2.0,
            "k_theta": np.linspace(-1, 1, 100),
        }
    )
    cache = BlockDataCache(
        block_path=Path("/fake"),
        final_sync_df=df,
        ms_axis=df["ms_axis"].to_numpy(),
        sample_rate_hz=30000.0,
        le_df=df,
        column_map=ColumnMap(
            pupil=detect_pupil_column(df),
            l_degrees="k_theta",
        ),
    )
    rec = EventRecord(
        event_id="e1",
        event_type="saccade",
        animal_call="A",
        experiment_date=None,
        block_num="001",
        timepoint_ms=500.0,
        start_ms=400,
        end_ms=600,
        row_index=50,
        arena_frame=None,
        l_eye_frame=50,
        r_eye_frame=None,
        note="",
        annotation_path=Path("a.json"),
        block_path=Path("/fake"),
    )
    log = LoadLog()
    from eye_tracking_system_tools.annotation.event_explorer.snippet_extractor import (
        STREAM_L_PUPIL,
    )

    snip = extract_eye_snippet(rec, cache, STREAM_L_PUPIL, 100.0, log)
    assert snip is not None
    assert snip.source == "frame"
    assert len(snip.time_rel_ms) > 0
    col = cache.column_map.pupil
    assert col is not None
    vals = pupil_values(df, col)
    assert vals is not None


# ------------------------------------------------------------------ the window

@pytest.fixture
def explorer(tmp_path, monkeypatch):
    pytest.importorskip("PyQt6")
    from PyQt6 import QtWidgets

    from eye_tracking_system_tools.annotation.event_explorer import app as explorer_app

    qt = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    monkeypatch.setattr(explorer_app.EventExplorerWindow, "_preview_selection", lambda self: None)
    block = tmp_path / "PV_1" / "2026_01_01" / "block_001"
    block.mkdir(parents=True)
    path = tmp_path / "out" / "PV_1_2026_01_01_block_001_annotations.json"
    path.parent.mkdir()

    def write(n):
        events = [
            {"id": f"e{i}", "event_type": "Blink", "timepoint_ms": 100.0 * i, "start_ms": 100.0 * i - 5,
             "end_ms": 100.0 * i + 5, **({"source": "pupil lost"} if i == 1 else {})}
            for i in range(n)
        ]
        path.write_text(json.dumps({"schema_version": 1, "animal_call": "PV_1", "block_num": "001",
                                    "experiment_date": "2026_01_01", "block_path": str(block),
                                    "events": events}))

    write(3)
    win = explorer_app.EventExplorerWindow([path], log_file=tmp_path / "log.txt")
    win.resize(1200, 800)
    win.show()
    qt.processEvents()
    win.rewrite = write
    win.path = path
    yield win
    win._dirty = False
    win.close()


def click(win, row, column, double=False):
    from PyQt6 import QtCore, QtTest, QtWidgets

    view = win._table.table_view()
    index = view.model().index(row, column)
    view.scrollTo(index)
    box = view.visualRect(index)
    at = box.center()
    if column == 0:  # the tick box itself
        option = QtWidgets.QStyleOptionViewItem()
        option.features |= QtWidgets.QStyleOptionViewItem.ViewItemFeature.HasCheckIndicator
        option.rect = box
        at = view.style().subElementRect(
            QtWidgets.QStyle.SubElement.SE_ItemViewItemCheckIndicator, option, view).center()
    QtTest.QTest.mouseClick(view.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=at)
    if double:
        QtTest.QTest.mouseDClick(view.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=at)


def test_a_click_on_the_tick_box_ticks_one_event(explorer):
    click(explorer, 1, 0)
    assert [r.event_id for r in explorer._table.selected_records()] == ["e1"]
    click(explorer, 2, 0)
    assert len(explorer._table.selected_records()) == 2
    click(explorer, 1, 0)
    assert [r.event_id for r in explorer._table.selected_records()] == ["e2"]


def test_the_table_has_room_beside_the_filters(explorer):
    assert explorer._table.table_view().viewport().height() > 200


def test_filter_by_source(explorer):
    source = explorer._filter_bar.source
    assert [source.itemText(i) for i in range(source.count())] == ["", "by hand", "pupil lost"]
    source.setCurrentText("pupil lost")
    assert explorer._table.filter_proxy().rowCount() == 1
    source.setCurrentText("by hand")
    assert explorer._table.filter_proxy().rowCount() == 2


def test_double_click_opens_the_event_in_block_annotator(explorer, monkeypatch):
    from PyQt6 import QtCore

    from eye_tracking_system_tools.annotation.block_annotator.app import _parse_args

    calls = []
    monkeypatch.setattr(QtCore.QProcess, "startDetached",
                        staticmethod(lambda program, args: calls.append(args) or True))
    click(explorer, 2, 1, double=True)
    args = _parse_args(calls[0][2:])
    assert calls[0][:2] == ["-m", "eye_tracking_system_tools.annotation.block_annotator"]
    assert args.event == "e2" and args.output == explorer.path.parent
    assert args.block.name == "block_001"


def test_reading_the_files_again_keeps_the_ticks(explorer):
    click(explorer, 1, 0)
    explorer.rewrite(5)
    explorer._reload_annotations()
    assert len(explorer._catalog) == 5
    assert [r.event_id for r in explorer._table.selected_records()] == ["e1"]
