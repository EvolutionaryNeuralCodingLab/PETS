"""Synthetic checks for the readers in ephys_analysis: saccades, arena events and the head sensor.

Block Annotator's suggestions use the arena and head readers.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from eye_tracking_system_tools.ephys_analysis import events as E
from eye_tracking_system_tools.ephys_analysis import imu as I
from eye_tracking_system_tools.ephys_analysis.blocks import AnalysisError, Block


def _block(tmp_path, animal="A1", date="2030_01_01", bid="001") -> Block:
    b = Block(tmp_path, animal, date, bid)
    (b.analysis / "saccades").mkdir(parents=True)
    return b


def _saccade_table(b: Block, rows):
    cols = ["Main", "eye", "concurrency", "saccade_on_ms", "saccade_off_ms", "magnitude_raw_angular",
            "bad_detections"]
    pd.DataFrame(rows, columns=cols).to_csv(b.saccade_csv, index=False)


def test_saccade_events_pairs_and_monocular(tmp_path):
    b = _block(tmp_path)
    _saccade_table(b, [
        [1, "L", "concurrent", 100.0, 150.0, 10.0, False],
        [1, "R", "concurrent", 104.0, 160.0, 20.0, False],
        [2, "L", "concurrent", 500.0, 540.0, 5.0, False],
        [2, "R", "concurrent", 498.0, 530.0, 7.0, True],     # bad: pair loses a partner
        [None, "L", "monocular", 300.0, 320.0, 3.0, False],
        [None, "R", "monocular", 700.0, 720.0, 4.0, False],
    ])
    ev = E.saccade_events(b)
    assert list(ev["group"]) == ["concurrent", "mono_L", "mono_R"]
    first = ev.iloc[0]
    assert (first.on_ms, first.off_ms, first["size"]) == (100.0, 160.0, 15.0)
    ev_l = E.saccade_events(b, pair_onset="L", pair_requires_both=False)
    assert list(ev_l["on_ms"]) == [100.0, 300.0, 500.0, 700.0]
    ev_r = E.saccade_events(b, pair_onset="R", pair_requires_both=False)
    assert 498.0 not in set(ev_r["on_ms"])                   # the bad row is gone


def test_exclude_near_and_mark_large():
    ev = pd.DataFrame({"on_ms": [0, 5000, 20000, 30000.0], "size": [1, 2, 3, 4.0],
                       "group": ["a", "a", "a", "b"]})
    kept = E.exclude_near(ev, np.array([10000.0]), 5000)
    assert list(kept["on_ms"]) == [0.0, 20000.0, 30000.0]     # 5000 is exactly 5000 away: dropped
    big = E.mark_large(ev, 1 / 3, by=("group",))
    assert list(big["large"]) == [False, False, True, True]


# ----------------------------------------------------------------------------- arena and head

START = pd.Timestamp("2030-01-01T10:00:00Z")


def _arena_block(tmp_path) -> Block:
    """200 arena frames, 10 ms apart; frame 0 is at 1000 ms on the block's clock."""
    b = _block(tmp_path)
    stamps = b.arena / "videos" / "frames_timestamps"
    stamps.mkdir(parents=True)
    pd.DataFrame({"0": START.timestamp() + np.arange(200) * 0.01}).to_csv(stamps / "top_20300101T100000.csv")
    pd.DataFrame({"Arena_frame": np.arange(200), "ms_axis": 1000 + np.arange(200) * 10.0}).to_csv(b.sync_csv)
    return b


def _wall(ms):
    return (START + pd.Timedelta(milliseconds=ms)).isoformat()


def test_arena_events_on_the_block_clock(tmp_path):
    b = _arena_block(tmp_path)
    assert E.arena_events(b).empty                            # no arena log: nothing, no error
    pd.DataFrame({"start_time": [_wall(200)], "end_time": [_wall(1500)], "trial_bugs": ["fly"]}).to_csv(
        b.arena / "trials_data.csv", index=False)
    pd.DataFrame({"time": [_wall(700), _wall(900)], "is_hit": [False, True], "in_block_trial_id": [1, 1],
                  "bug_type": ["fly", "fly"]}).to_csv(b.arena / "screen_touches.csv", index=False)
    ev = E.arena_events(b)
    assert list(ev["kind"]) == ["trial_start", "strike_miss", "strike_hit", "trial_end"]
    np.testing.assert_allclose(ev["ms"].astype(float), [1200, 1700, 1900, 2500], atol=10)   # one frame
    assert set(ev["trial"]) == {1}


def test_head_speed_on_the_block_clock(tmp_path):
    b = _arena_block(tmp_path)
    assert I.head_speed(b) is None                            # no head sensor
    (b.path / "imu").mkdir()
    gyro = pd.DataFrame({"Gyro Vec": ["(3.0, 4.0, 0.0)"] * 150})
    gyro.to_csv(b.path / "imu" / "Recording_30_01_01_09_00_00.csv")
    ms, speed = I.head_speed(b)
    assert len(ms) == 150 and ms[0] == 1000 and ms[-1] == 2490 and np.allclose(speed, 5)
    gyro.to_csv(b.path / "imu" / "Recording_30_01_01_09_30_00.csv")
    with pytest.raises(AnalysisError, match="2 IMU files"):
        I.head_speed(b)


def test_head_speed_per_ms_fills_forward():
    h = I.head_speed_per_ms(np.array([0.0, 16.7, 33.3]), np.array([1.0, 2.0, 3.0]), 60)
    assert h[0] == 1 and h[16] == 1 and h[17] == 2 and h[49] == 3 and np.isnan(h[51])
