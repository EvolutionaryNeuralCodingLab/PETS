"""The eye cameras' alignment and the frame-time files, on made-up videos with a known delay."""

from __future__ import annotations

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd
import pytest

from eye_tracking_system_tools.preprocessing import frame_times as ft

FS = 20000.0
STEP = 16.0      # ms between frames
READ = 15.0      # ms from the top row to the bottom row
HEIGHT, WIDTH = 480, 64
OFF = 32.0       # ms the LEDs are off
RNG = np.random.default_rng(0)


def eye_movie(path, taken_ms, blinks_ms):
    """A video lit by the LEDs: each row is exposed for 10 ms, later rows later."""
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 60, (WIDTH, HEIGHT))
    rows = np.arange(HEIGHT) / HEIGHT * READ
    for t in taken_ms:
        start = t + rows
        dark = np.zeros(HEIGHT)
        for b in blinks_ms[np.abs(blinks_ms - t) < 200]:
            dark += np.clip(np.minimum(start + 10, b + OFF / 2) - np.maximum(start, b - OFF / 2), 0, None) / 10
        pic = np.repeat((200 * (1 - dark))[:, None], WIDTH, axis=1).astype(np.uint8)
        out.write(cv2.merge([pic] * 3))
    out.release()


@pytest.fixture(scope="module")
def made_up(tmp_path_factory):
    """A block of 40 s with a blink every 4 s. The signals come 30 ms after the picture."""
    root = tmp_path_factory.mktemp("block")
    blinks = 3000.0 + 4007.0 * np.arange(9)
    block = SimpleNamespace(sample_rate=FS, analysis_path=root / "analysis", arena_videos=[])
    block.analysis_path.mkdir()
    cols = {}
    for eye, n, start in (("left", 2500, 100.0), ("right", 2480, 180.0)):
        side = eye[0].upper()
        folder = root / f"{side}E"
        folder.mkdir()
        taken = start + STEP * np.arange(n)
        taken[n // 2:] += 48.0  # the camera skipped three frames
        eye_movie(folder / "v.mp4", taken, blinks)
        pd.DataFrame({"timestamp_ns": (taken * 1e6).astype(np.int64)}).to_csv(
            folder / "v_timestamps.csv", index=False)
        signal = taken + 30.0 + RNG.uniform(-7, 7, n)
        signal[0] -= 6.0
        cols[f"{side}_eye_TTL"] = pd.Series(np.round(signal * FS / 1000))
        setattr(block, "l_e_path" if eye == "left" else "r_e_path", folder)
        setattr(block, "le_videos" if eye == "left" else "re_videos", [str(folder / "v.mp4")])
        setattr(block, "le_frame_val_list" if eye == "left" else "re_frame_val_list", [100.0] * n)
        setattr(block, f"taken_{eye}", taken)
    arena = 50.0 + 16.9 * np.arange(2400)
    cols["Arena_TTL"] = pd.Series(np.round(arena * FS / 1000))
    cols["Arena_TTL_frame"] = pd.Series(np.arange(2400.0))
    cols["LED_driver_fall"] = pd.Series(np.round((blinks - OFF / 2) * FS / 1000))
    cols["LED_driver"] = pd.Series(np.round((blinks + OFF / 2) * FS / 1000))
    block.oe_events = pd.DataFrame(cols)
    return block


def test_delay_is_measured_and_removed(made_up):
    left, right, report = ft.align_eyes(made_up)
    for eye, df in (("left", left), ("right", right)):
        assert report[eye]["status"] == "measured", report[eye]
        assert report[eye]["blinks"] >= 7
        # A frame's time is when the middle row was in the middle of its exposure.
        true = getattr(made_up, f"taken_{eye}") + READ / 2 + 5.0
        error = df.index.to_numpy() * 1000 / FS - true
        assert abs(np.median(error)) < 2.0
        assert np.ptp(error) < 1.5
        assert np.abs(np.diff(error)).max() < 0.11, "frames next to a gap must keep their real spacing"
        assert abs(report[eye]["top_to_bottom_ms"] - READ) < 3.0


def test_crossed_signals_stop_the_alignment(made_up):
    swap = {"L_eye_TTL": "R_eye_TTL", "R_eye_TTL": "L_eye_TTL"}
    crossed = SimpleNamespace(**{**vars(made_up), "oe_events": made_up.oe_events.rename(columns=swap)})
    with pytest.raises(ft.CrossedCameraSignals, match="Manual TTL mapping"):
        ft.align_eyes(crossed)


def test_crossed_signals_are_seen_by_timing_when_the_counts_are_alike():
    a, b = STEP * np.arange(3000.0), STEP * np.arange(3000.0)
    a[1000:] += 200
    b[2200:] += 200
    noise = lambda: RNG.uniform(-7, 7, 3000)
    assert ft.camera_signals(a, b, a + noise(), b + noise())[0] == "in order"
    assert ft.camera_signals(a, b, b + noise(), a + noise())[0] == "crossed"
    even = STEP * np.arange(3000.0)
    assert ft.camera_signals(even, even, even + noise(), even + noise())[0] == "cannot tell"


def test_without_blinks_the_usual_delay_is_removed_and_said(made_up):
    _, _, report = ft.align_eyes(made_up, use_leds=False)
    assert report["left"]["status"] == "usual delay"
    assert report["left"]["removed_ms"] == ft.USUAL_DELAY_MS
    assert "! 0 usable LED blinks" in ft.describe_alignment(report)


def test_blinks_that_disagree_are_not_used():
    y = np.zeros((10, ft.BANDS)) + 28
    y += np.array([-20, 20] * 5)[:, None]
    assert ft.delay_at_row(y, HEIGHT, 240)["spread_ms"] > ft.MAX_SPREAD_MS


def test_lost_signals_fall_back_to_the_first_one():
    t = STEP * np.arange(3000.0)
    times, info = ft.camera_to_oe(t, 500 + t[:2000])
    assert info["clock"] == "first signal only"
    np.testing.assert_allclose(times, 500 + t)


def test_shift_by_hand_moves_times_and_adds_up(made_up):
    left, _, report = ft.align_eyes(made_up)
    moved = ft.shift_eye_df_by_ms(left, 5.0, FS)
    np.testing.assert_array_equal(moved.index - left.index, 100)
    np.testing.assert_array_equal(moved["frame_idx"], left["frame_idx"])
    np.testing.assert_allclose(moved["oe_time_s"], left["oe_time_s"] + 0.005)
    twice = ft.add_by_hand(ft.add_by_hand(report, 5, 0), -2, 1)
    assert (twice["left"]["by_hand_ms"], twice["right"]["by_hand_ms"]) == (3.0, 1.0)
    assert report["left"]["by_hand_ms"] == 0.0
    assert "by hand only" in ft.describe_alignment(ft.add_by_hand(None, 1, 1))


def test_files_hold_every_frame_and_agree_with_the_grid(made_up):
    from eye_tracking_system_tools.preprocessing.block_sync_core import (
        build_final_sync_df_merge_nearest,
    )

    left, right, report = ft.align_eyes(made_up)
    folder = ft.write_frame_times(made_up, left, right, report)
    saved = ft.load_frame_times(made_up.analysis_path, "left_eye")
    assert list(saved["frame"]) == list(range(2500))
    grid = build_final_sync_df_merge_nearest(made_up, left, right, export_csv=False, verbose=False)
    both = grid.dropna(subset=["L_eye_frame"]).merge(saved, left_on="L_eye_frame", right_on="frame")
    assert len(both) > 2000
    assert (np.abs(both["Arena_TTL"] - both["oe_sample"]) * 1000 / FS).quantile(0.95) < 8.5
    assert json.loads((folder / "alignment.json").read_text())["left"]["status"] == "measured"

    (folder / "mine.txt").write_text("keep")
    ft.write_frame_times(made_up, left, right, report)
    aside = list(made_up.analysis_path.glob("_superseded_*_frame_times"))
    assert len(aside) == 1 and (aside[0] / "mine.txt").read_text() == "keep"


def test_sample_block_arena_check(sample_block):
    sample_block.handle_arena_files()
    sample_block.parse_open_ephys_events()
    result = ft.check_arena_leds(sample_block)
    assert result["status"] in ("fits", "off by whole frames", "not checked")
    if "offset_frames" in result:
        assert abs(result["offset_frames"]) <= 2
        assert result["blinks_that_agree"] > 0.7


def test_sync_tab_aligns_builds_and_exports(qapp_session, made_up, monkeypatch):
    from PyQt6 import QtWidgets

    from eye_tracking_system_tools.annotation.preprocessing_gui.models import GuiState
    from eye_tracking_system_tools.annotation.preprocessing_gui.config_io import PreprocConfig
    from eye_tracking_system_tools.annotation.preprocessing_gui.tabs import sync_tab as module

    said = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a, **k: said.append(a[2]))
    monkeypatch.setattr(module, "load_led_manual_replacement", lambda *a: None)
    made_up.block_path = made_up.analysis_path.parent
    tab = module.SyncTab(GuiState(), PreprocConfig())
    monkeypatch.setattr(tab, "_require_blocksync", lambda: made_up)
    monkeypatch.setattr(tab, "_sanitize_blocksync_artifacts", lambda b: None)

    tab._run_simple_sync_build()
    assert not said, said
    assert "Left: measured" in tab._alignment_text.toPlainText()
    before = tab._state.df_left_simple_sync.index[0]
    tab._run_build_final_df()
    tab._run_verify_final_df()
    assert tab._btn_export_final.isEnabled()

    tab._left_shift.setValue(4.0)
    tab._run_apply_shifts()
    assert tab._state.df_left_simple_sync.index[0] - before == 80
    assert tab._left_shift.value() == 0.0
    assert tab._state.final_sync_df is None and not tab._btn_export_final.isEnabled()

    tab._run_build_final_df()
    tab._run_verify_final_df()
    tab._run_export_final_df()
    assert not said, said
    saved = json.loads((made_up.analysis_path / "frame_times" / "alignment.json").read_text())
    assert saved["left"]["by_hand_ms"] == 4.0
    assert "arena_leds" in saved

    # Tables read back from disk hold the times before alignment: they cannot be exported.
    from eye_tracking_system_tools.annotation.preprocessing_gui import analysis_artifacts as art
    art._load_simple_sync_left(None, None, made_up, tab._state, None)
    assert tab._state.df_left_simple_sync.index[0] > 1000, "times must survive reloading"
    tab._run_build_final_df()
    assert "not aligned" in said[-1]
