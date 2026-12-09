"""Tests for eye position QC (spike-and-return), the per-eye DLC cutoff, and the re-run-from-DLC file handling."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from eye_tracking_system_tools.preprocessing import eye_position_qc as ds
from eye_tracking_system_tools.preprocessing.batch import rerun_from_dlc as rr


def _trace(n=200, seed=0, noise=0.1):
    rng = np.random.default_rng(seed)
    return np.arange(n), 100 + rng.normal(0, noise, n), 80 + rng.normal(0, noise, n)


def _evidence(frames, weak=()):
    ev = pd.DataFrame({"n_points": 12, "max_gap_deg": 40.0}, index=pd.Index(frames, name="eye_frame"))
    for f in weak:
        ev.loc[f, ["n_points", "max_gap_deg"]] = [6, 200.0]
    return ev


def test_spike_with_weak_keypoints_is_flagged_report_only():
    f, x, y = _trace()
    x[50:52] += 5  # out for two frames, back at 52
    ev, flagged, info = ds.find_spike_events(f, x, y, _evidence(f, weak=[50]))
    assert flagged.tolist() == [50, 51]
    assert ev.iloc[0].action == "flagged" and ev.iloc[0].n_frames == 2
    assert "few_points" in ev.iloc[0].reasons and "half_ring" in ev.iloc[0].reasons
    assert info["jump_px"] == 2.0  # the floor: this trace's own jitter is far below it


def test_spike_without_evidence_is_kept_and_reported():
    f, x, y = _trace()
    x[50] += 5
    ev, flagged, info = ds.find_spike_events(f, x, y, _evidence(f))
    assert flagged.size == 0
    assert ev.iloc[0].action == "kept_no_evidence" and info["n_kept_no_evidence"] == 1


def test_step_is_left_alone_even_with_weak_keypoints():
    f, x, y = _trace()
    x[50:] += 8  # a saccade: leaves and stays
    ev, flagged, info = ds.find_spike_events(f, x, y, _evidence(f, weak=[50, 51]))
    assert flagged.size == 0 and ev.empty and info["n_steps_left_alone"] == 1


def test_return_later_than_max_frames_is_a_step():
    f, x, y = _trace()
    x[50:60] += 5  # back after 10 frames > 6
    ev, flagged, _ = ds.find_spike_events(f, x, y, _evidence(f, weak=range(50, 60)))
    assert flagged.size == 0 and ev.empty


def test_catalogued_frames_are_skipped():
    f, x, y = _trace()
    x[50] += 5
    ev, flagged, info = ds.find_spike_events(f, x, y, _evidence(f, weak=[50]), skip_frames=[50])
    assert flagged.size == 0 and ev.iloc[0].action == "skipped_catalogued"


def test_threshold_follows_the_block_noise():
    f, x, y = _trace(noise=1.0)  # noisy block: the bar rises above the floor
    th = ds.jump_thresholds(x, y, ds.PositionQcParams())
    assert th["jump_px"] > 2.0 and th["return_px"] == pytest.approx(0.5 * th["jump_px"])


def test_nan_gaps_and_nonconsecutive_frames():
    f, x, y = _trace()
    x[49] = np.nan  # no base: not an event
    x[50] += 5
    ev, flagged, _ = ds.find_spike_events(f, x, y, _evidence(f, weak=[50]))
    assert flagged.size == 0
    with pytest.raises(ValueError):
        ds.find_spike_events(np.array([0, 2, 3]), np.zeros(3), np.zeros(3), _evidence([0, 2, 3]))


def test_unknown_spike_parameter_is_refused():
    with pytest.raises(KeyError):
        ds.PositionQcParams.from_dict({"jump_px": 3})


def test_keypoint_evidence_counts_and_gap():
    t = np.radians(np.arange(0, 360, 30))  # 12 points around (0, 0)
    X, Y = np.cos(t)[None, :].repeat(2, 0), np.sin(t)[None, :].repeat(2, 0)
    L = np.full((2, 12), 0.9)
    L[1, 6:] = 0.2  # frame 1: half the ring is weak
    ev = ds.keypoint_evidence(X, Y, L, 0.5, np.zeros(2), np.zeros(2))
    assert ev.n_points.tolist() == [12, 6]
    assert ev.max_gap_deg[0] == pytest.approx(30) and ev.max_gap_deg[1] == pytest.approx(210)


def test_per_frame_trace_fills_missing_frames():
    df = pd.DataFrame({"L_eye_frame": [0, 0, 1, 3, np.nan], "cx": [1, 9, 2, 4, 7], "cy": [1, 9, 2, 4, 7]})
    f, x, y = ds.per_frame_trace(df, "L_eye_frame", "cx", "cy")
    assert f.tolist() == [0, 1, 2, 3] and x[0] == 1 and np.isnan(x[2])


# ---------------------------------------------------------------- per-eye cutoff in read_dlc_data
def test_read_dlc_data_uses_per_eye_thresholds(tmp_path, monkeypatch):
    from eye_tracking_system_tools.preprocessing.BlockSync_class import BlockSync

    block = object.__new__(BlockSync)
    block.analysis_path = tmp_path
    block.l_e_path, block.r_e_path = tmp_path / "LE", tmp_path / "RE"
    block.l_e_path.mkdir()
    block.r_e_path.mkdir()
    block.sample_rate = 20000
    for p in (block.l_e_path / "tDLC_a.csv", block.r_e_path / "tDLC_a.csv"):
        p.write_text("scorer,s\nbodyparts,Pupil_1\ncoords,x\n0,1\n")
    block.final_sync_df = pd.DataFrame({"Arena_frame": [0], "L_eye_frame": [0], "R_eye_frame": [0],
                                        "Arena_TTL": [0]})
    seen = []

    def fake(_csv, thr, **_k):
        seen.append(thr)
        return pd.DataFrame({"center_x": [1.0]})

    monkeypatch.setattr(BlockSync, "eye_tracking_analysis", staticmethod(fake))
    block.read_dlc_data(threshold_to_use=0.7, threshold_left=0.5, export=False, overwrite=True)
    assert seen == [0.5, 0.7]
    seen.clear()
    block.read_dlc_data(threshold_to_use=0.8, export=False, overwrite=True)
    assert seen == [0.8, 0.8]
    assert "ms_axis" in block.le_df and "ms_axis" in block.re_df


# ---------------------------------------------------------------- re-run file handling
def _analysis(tmp_path):
    a = tmp_path / "block_001" / "analysis"
    a.mkdir(parents=True)
    for f in ("le_df.csv", "re_df.csv", "left_eye_data.csv", "right_eye_data.csv", "left_eye_data_raw.csv",
              "left_eye_data_raw_verified.csv", "left_kerr_angle_raw.csv", "right_kerr_angle_raw.csv",
              "noise_epochs_left.csv", "noise_epochs_right.csv", "ellipse_geometry_meta.json"):
        (a / f).write_text(f)
    return a


def test_set_aside_moves_only_the_eye_and_loses_nothing(tmp_path):
    a = _analysis(tmp_path)
    before = {p.name: p.read_text() for p in a.iterdir()}
    sup = rr.set_aside(a, "left", "why", "20261209_1200")
    moved = {"le_df.csv", "left_eye_data.csv", "left_eye_data_raw.csv", "left_eye_data_raw_verified.csv",
             "left_kerr_angle_raw.csv"}
    left_in_place = {p.name for p in a.iterdir() if p.is_file()}
    assert not moved & left_in_place
    assert {"re_df.csv", "right_eye_data.csv", "right_kerr_angle_raw.csv", "noise_epochs_right.csv",
            "noise_epochs_left.csv", "ellipse_geometry_meta.json"} <= left_in_place
    kept = {p.name: p.read_text() for p in sup.iterdir() if p.name != "README.txt"}
    for name, text in before.items():  # every original still exists somewhere, unchanged
        assert (a / name).exists() or kept.get(name) == text
    assert kept["noise_epochs_left.csv"] == "noise_epochs_left.csv"
    with pytest.raises(FileExistsError):
        rr.set_aside(a, "left", "why", "20261209_1200")


def test_mark_needs_redo_keeps_the_other_eye(tmp_path):
    a = _analysis(tmp_path)
    rr.mark_needs_redo(a, "right", "x", "s1", "run1")
    rr.mark_needs_redo(a, "left", "y", "s2", "run2")
    d = json.loads((a / "needs_redo.json").read_text())
    assert d["right"]["why"] == "x" and d["left"]["redo"] == rr.REDO


def test_label_saccade_overlap():
    ev = pd.DataFrame({"start_frame": [10, 50], "end_frame": [11, 52]})
    out = rr.label_saccade_overlap(ev, [(12, 14), (100, 101)])
    assert out.on_detected_saccade.tolist() == [True, False]
