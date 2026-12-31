"""Arena picture times: the pulse end plus half the exposure, on a made-up recording."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from eye_tracking_system_tools.preprocessing import arena_times as at
from eye_tracking_system_tools.preprocessing.BlockSync_class import BlockSync
from eye_tracking_system_tools.preprocessing.block_sync_core import build_final_sync_df_merge_nearest

FS = 20000.0
STEP, PULSE = 16.9, 11.95
N = 1500            # pulses while the block runs
OFF = 32.0          # ms the LEDs are off
CAMERAS = {"top": 15000, "front": 10000}


def make_block(root, *, missed=0, ends_with_pause=True, line_high=False, blinks=()):
    """Pulses before a pause, N during the block, and after another pause.

    The cameras miss the first ``missed`` pulses, and take one picture after the last pause.
    ``line_high``: the line stays high in the pauses, so that a lone pulse end comes first.
    """
    start = 500 + STEP * 40 + 9000
    after = start + STEP * N + 9000
    ups = np.r_[500 + STEP * np.arange(40), start + STEP * np.arange(N), after + STEP * np.arange(20)]
    downs = ups + PULSE
    if line_high:  # the pulse before each pause ends only just before the next train
        for i in (39, 40 + N - 1):
            downs[i] = ups[i + 1] - (STEP - PULSE)
    ups, downs = np.round(ups * FS / 1000), np.round(downs * FS / 1000)
    rows = [(2, s, 1) for s in ups] + [(2, s, 0) for s in downs]
    rows += [(line, s, state) for line in (1, 3) for s in range(200, 5000, 400) for state in (0, 1)]
    folder = root / "oe_files" / "rec"
    folder.mkdir(parents=True)
    events = pd.DataFrame(rows, columns=["line", "sample_number", "state"]).sort_values("sample_number")
    events.to_csv(folder / "events.csv")

    first = np.flatnonzero(downs > ups[40])[0] + missed
    count = N - missed + (1 if ends_with_pause else -5)
    shutter = np.sort(downs)[first:first + count] * 1000 / FS
    videos = root / "arena_videos" / "videos"
    (videos / "frames_timestamps").mkdir(parents=True)
    text = "arena_modules:\n  cameras:\n    flir: x\ncameras:\n"
    for k, (cam, exposure) in enumerate(CAMERAS.items()):
        (videos / f"{cam}_1.mp4").touch()
        clock = 1.75e9 + k + shutter / 1000 * (1 + 2e-5)  # its own zero and its own speed
        pd.Series(clock).to_csv(videos / "frames_timestamps" / f"{cam}_1.csv")
        text += f"  {cam}:\n    always_on: 1\n    exposure: {exposure}\n    image_size:\n    - 1080\n    module: flir\n"
    (root / "arena_videos" / "config.yaml").write_text(text + "other: 1\n")
    (root / "arena_videos" / "trials_data.csv").write_text("a,b\n1,2\n")

    block = SimpleNamespace(sample_rate=FS, block_path=root, oe_dirname="rec", arena_videos=[])
    cols = {"Arena_TTL": pd.Series(ups), "Arena_TTL_frame": pd.Series(np.arange(len(ups)) - 41.0)}
    blinks = np.asarray(blinks, float)
    cols["LED_driver_fall"] = pd.Series(np.round((blinks - OFF / 2) * FS / 1000))
    cols["LED_driver"] = pd.Series(np.round((blinks + OFF / 2) * FS / 1000))
    block.oe_events = pd.DataFrame(cols)  # numbered one signal late: must not matter
    return block, shutter


@pytest.mark.parametrize("missed", [0, 1, 3])
@pytest.mark.parametrize("line_high", [False, True])
def test_pictures_get_the_end_of_their_pulse_plus_half_the_exposure(tmp_path, missed, line_high):
    block, shutter = make_block(tmp_path, missed=missed, line_high=line_high)
    table, report = at.arena_times(block)
    assert report["status"] == "matched to the pulses", report
    assert (report["camera"], report["exposure_ms"], report["pulse_ms"]) == ("top", 15.0, PULSE)
    assert report["next_best_misfit_ms"] > 5
    assert list(table["frame"]) == list(range(len(shutter)))
    np.testing.assert_allclose(table["ms_axis"], shutter + 7.5, atol=0.06)


def test_without_a_pause_in_the_video_the_first_pulse_is_taken_and_said(tmp_path):
    block, shutter = make_block(tmp_path, ends_with_pause=False)
    table, report = at.arena_times(block)
    assert report["status"] == "first pulse after the pause"
    np.testing.assert_allclose(table["ms_axis"], shutter + 7.5, atol=0.06)
    assert "! the video has no pause" in at.describe_arena(report)


@pytest.mark.parametrize("ahead_s, speed", [(3 * 3600, 1), (-86400, 1 + 1 / 3600), (0, 1 - 10 / 3600)])
def test_the_arena_computers_clock_need_not_agree_with_open_ephys(tmp_path, ahead_s, speed):
    block, shutter = make_block(tmp_path)
    for f in (tmp_path / "arena_videos" / "videos" / "frames_timestamps").glob("*.csv"):
        clock = pd.read_csv(f, index_col=0)
        (clock.iloc[0] + ahead_s + (clock - clock.iloc[0]) * speed).to_csv(f)
    table, report = at.arena_times(block)
    assert report["status"] == "matched to the pulses", report
    np.testing.assert_allclose(table["ms_axis"], shutter + 7.5, atol=0.06)


def test_a_clock_that_fits_nothing_changes_nothing(tmp_path):
    block, _ = make_block(tmp_path)
    f = tmp_path / "arena_videos" / "videos" / "frames_timestamps" / "top_1.csv"
    clock = pd.read_csv(f, index_col=0)
    clock.iloc[700:] += 0.0169  # the camera skipped a pulse on the way
    clock.to_csv(f)
    table, report = at.arena_times(block)
    assert report["status"] == "not corrected" and "fit no run of pulses" in report["why"]
    numbered = block.oe_events["Arena_TTL"]
    np.testing.assert_array_equal(table["oe_sample"], numbered)
    assert "! timed by the start of its signals" in at.describe_arena(report)


def test_missing_files_are_said_not_raised(tmp_path):
    block, _ = make_block(tmp_path)
    (tmp_path / "arena_videos" / "config.yaml").unlink()
    _, report = at.arena_times(block)
    assert report["exposure_ms"] == at.USUAL_EXPOSURE_MS and "no exposure" in report["notes"][0]
    (tmp_path / "oe_files" / "rec" / "events.csv").unlink()
    assert "no events.csv" in at.arena_times(block)[1]["why"]


def test_the_grid_shows_the_picture_taken_nearest_to_each_tick(tmp_path):
    block, shutter = make_block(tmp_path)
    middle = shutter + 7.5
    eye = pd.DataFrame({"frame_idx": np.arange(3000), "brightness": 1.0},
                       index=pd.Index((10000 + 16 * np.arange(3000)) * 20, name="oe_sample"))
    eye["oe_time_s"] = eye.index / FS
    grid = build_final_sync_df_merge_nearest(block, eye, eye, export_csv=False, verbose=False)
    ms = grid["Arena_TTL"].to_numpy() * 1000 / FS
    inside = (ms > middle[0] + 20) & (ms < middle[-2] - 20)
    away = np.abs(ms[inside] - middle[grid["Arena_frame"][inside].astype(int)])
    best = np.abs(ms[inside][:, None] - middle[None, :]).min(1)
    np.testing.assert_allclose(away, best, atol=0.1)  # a tie may go either way
    assert grid["Arena_frame"][ms < middle[0] - 20].isna().all(), "no picture outside the video"


@pytest.mark.parametrize("start", ["window", "index 0"])
def test_a_hand_set_window_numbers_the_signals_like_the_automatic_one(tmp_path, start):
    make_block(tmp_path)
    events = tmp_path / "oe_files" / "rec" / "events.csv"
    lines = {"Arena_TTL": 2, "L_eye_TTL": 1, "R_eye_TTL": 3}
    raw = pd.read_csv(events)
    ups = np.sort(raw[(raw["line"] == 2) & (raw["state"] == 1)]["sample_number"].to_numpy())
    i = 40 if start == "window" else 0
    window = {"arena_start_timestamp": ups[i], "arena_end_timestamp": ups[40 + N - 1], "arena_start_index": i}
    me = SimpleNamespace(sample_rate=FS)
    by_hand, *_ = BlockSync.oe_events_parser(me, events, None, manual_line_map=lines, arena_window=window)
    numbered = by_hand.dropna(subset=["Arena_TTL_frame"])
    assert numbered["Arena_TTL"].min() == ups[i]
    assert numbered.loc[numbered["Arena_TTL"].idxmin(), "Arena_TTL_frame"] == 0
    if i:
        auto, *_ = BlockSync.oe_events_parser(me, events, None, manual_line_map=lines)
        pd.testing.assert_frame_equal(auto, by_hand)


def led_movie(path, middles, blinks):
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 50, (64, 64))
    for i, m in enumerate(middles):
        x = 2 + 12 * (i // 100 % 4)  # the head moves: lights that never move are ignored
        dark = sum(max(0.0, min(m + 7.5, b + OFF / 2) - max(m - 7.5, b - OFF / 2)) / 15 for b in blinks)
        pic = np.full((64, 64), 60, np.uint8)
        pic[8:8 + int(round(48 * (1 - min(dark, 1)))), x:x + 10] = 255
        out.write(cv2.merge([pic] * 3))
    out.release()


class JumpsEarly:
    """A video in which every jump lands one picture early."""

    def __init__(self, path):
        self.cap = real_capture(path)

    def set(self, what, value):
        return self.cap.set(what, max(value - 1, 0) if what == cv2.CAP_PROP_POS_FRAMES else value)

    def __getattr__(self, name):
        return getattr(self.cap, name)


real_capture = cv2.VideoCapture


def test_the_led_check_accepts_right_times_and_refuses_a_frame_off(tmp_path, monkeypatch):
    blinks = 13000 + 2503.0 * np.arange(8)
    block, shutter = make_block(tmp_path, blinks=blinks)
    video = tmp_path / "arena_videos" / "videos" / "top_1.mp4"
    led_movie(video, shutter + 7.5, blinks)
    block.arena_videos = [str(video)]
    table, report = at.arena_times(block)
    good = at.check_arena_leds(block, table)
    assert good["status"] == "fits" and abs(good["offset_ms"]) < 3, good
    assert good["blinks_seen"] >= 6
    assert "Check: fits the LEDs" in at.describe_arena(report, good)

    late = table.assign(ms_axis=table["ms_axis"] + STEP)
    bad = at.check_arena_leds(block, late)
    assert (bad["status"], bad["offset_frames"]) == ("does not fit", 1)
    assert "does NOT fit" in at.describe_arena(report, bad)

    monkeypatch.setattr(at.cv2, "VideoCapture", JumpsEarly)
    assert at.check_arena_leds(block, table)["offset_ms"] == pytest.approx(good["offset_ms"], abs=0.2)


def test_sample_block_arena_times(sample_block):
    sample_block.handle_arena_files()
    sample_block.parse_open_ephys_events()
    table, report = at.arena_times(sample_block)
    assert report["status"] == "matched to the pulses"
    assert report["clock_misfit_ms"] < 0.2
    leds = at.check_arena_leds(sample_block, table)
    assert leds["status"] == "fits" and abs(leds["offset_ms"]) < 2
    assert leds["pictures"] == leds["video_frames"]
