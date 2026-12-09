"""Tests for the one-section DLC check (cutoff vs model problem)."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import yaml

from eye_tracking_system_tools.analysis.dlc_validation import section_check as sc


def _ring(n_frames=4, n_pts=12, cx=100.0, cy=80.0, a=20.0, b=12.0):
    t = 2 * np.pi * np.arange(n_pts) / n_pts
    X = np.tile(cx + a * np.cos(t), (n_frames, 1))
    Y = np.tile(cy + b * np.sin(t), (n_frames, 1))
    return X, Y


def test_count_above_is_strict_and_handles_nan():
    L = np.array([[0.7, 0.71, np.nan, 0.96], [0.3, 0.3, 0.3, 0.3]])
    c = sc.count_above(L, [0.95, 0.7, 0.3])
    assert c["n_above_0.95"].tolist() == [1, 0]
    assert c["n_above_0.7"].tolist() == [2, 0]  # 0.7 itself does not pass, as in the pipeline
    assert c["n_above_0.3"].tolist() == [3, 0]


def test_fit_per_cutoff_gates_at_six_points():
    X, Y = _ring(1)
    L = np.full((1, 12), 0.6)
    L[0, :5] = 0.99  # only 5 above 0.95: no fit there
    f = sc.fit_per_cutoff(X, Y, L, [0.95, 0.5]).set_index("cutoff")
    assert not f.loc[0.95, "fit"] and f.loc[0.95, "n_used"] == 5
    assert f.loc[0.5, "fit"] and f.loc[0.5, "n_used"] == 12
    assert abs(f.loc[0.5, "center_x"] - 100) < 1e-6 and f.loc[0.5, "residual_pct"] < 1e-6


def test_band_offsets_separate_right_points_from_wrong_ones():
    X, Y = _ring(2)
    L = np.full((2, 12), 0.9)
    L[:, 8:] = 0.4  # four low-likelihood points per frame
    # frame 1: the low-likelihood points are pushed far out from the pupil centre
    X[1, 8:] = 100 + 2.0 * (X[1, 8:] - 100)
    Y[1, 8:] = 80 + 2.0 * (Y[1, 8:] - 80)
    off = sc.band_offsets(X, Y, L, reference_cutoff=0.7)
    low0 = off[(off.frame_in_window == 0) & (off.likelihood < 0.7)].offset_pct
    low1 = off[(off.frame_in_window == 1) & (off.likelihood < 0.7)].offset_pct
    assert low0.max() < 0.5  # on the ellipse: a cutoff problem
    assert low1.min() > 10   # off it (% of diameter): a model problem
    t = sc.band_table(off)
    assert t.loc[t.band == "0.30-0.50", "n_points"].item() == 8
    assert t.loc[t.band == "0.70-0.95", "n_points"].item() == 16


def test_band_offsets_skips_frames_without_reference():
    X, Y = _ring(1)
    L = np.full((1, 12), 0.5)
    assert sc.band_offsets(X, Y, L, 0.7).empty


def test_cutoff_summary_counts_jumps():
    X, Y = _ring(4)
    X[2] += 10  # one jump out, one back
    L = np.full((4, 12), 0.9)
    s = sc.cutoff_summary(sc.fit_per_cutoff(X, Y, L, [0.7]), 4).iloc[0]
    assert s.yield_pct == 100
    assert s.jumps_gt5px_per_min == 2 / 4 * 3600


def test_right_frames_for_left_maps_by_shared_tick():
    sync = pd.DataFrame({"L_eye_frame": [np.nan, 0, 1, 2, 3], "R_eye_frame": [0, 2, 3, 4, 5]})
    assert sc.right_frames_for_left(sync, np.array([0, 2, 3])).tolist() == [2, 4, 5]


def _write_dlc_csv(path, X, Y, L, names):
    cols = pd.MultiIndex.from_tuples([("s", n, k) for n in names for k in ("x", "y", "likelihood")],
                                     names=["scorer", "bodyparts", "coords"])
    data = np.stack([X, Y, L], axis=2).reshape(len(X), -1)
    pd.DataFrame(data, columns=cols).to_csv(path)


def test_read_and_run_end_to_end(tmp_path):
    names = [f"Pupil_{i}" for i in range(1, 13)]
    n = 120
    X, Y = _ring(n)
    L = np.full((n, 12), 0.9)
    root = tmp_path / "exp"
    block = root / "A" / "2026_01_01" / "block_001"
    for eye in ("LE", "RE"):
        d = block / "eye_videos" / eye / "A_t1"
        d.mkdir(parents=True)
        _write_dlc_csv(d / "A_t1DLC_test.csv", X, Y, L, names)
    (block / "analysis").mkdir()
    pd.DataFrame({"Arena_TTL": np.arange(n), "L_eye_frame": np.arange(n),
                  "R_eye_frame": np.arange(n)}).to_csv(block / "analysis" / "final_sync_df.csv", index=False)
    (block / "analysis" / "autosync_report.json").write_text(json.dumps({"dlc": {"left": {"uncertainty_thr": 0.7}}}))

    x, y, lk, nm = sc.read_pupil_keypoints(block / "eye_videos/LE/A_t1/A_t1DLC_test.csv")
    assert nm == names and x.shape == (n, 12) and np.allclose(lk, 0.9)

    cfg = {"experiments": str(root), "animal": "A", "day": "2026_01_01", "block": "001",
           "window_s": [0.5, 1.5], "fps": 60, "cutoffs": [0.95, 0.7], "tag": "t", "date": "2026-01-01",
           "render_clip": False}
    out = sc.run(cfg)
    assert out == root / "A" / "_analysis" / "dlc_section_check" / "2026-01-01_t"
    m = json.loads((out / "run_manifest.json").read_text())
    assert m["counts"]["n_frames"] == 60
    assert m["counts"]["block_threshold_used"] == {"left": 0.7}
    s = pd.read_csv(out / "summary_per_cutoff.csv").set_index(["eye", "cutoff"])
    assert s.loc[("LE", 0.95), "yield_pct"] == 0 and s.loc[("LE", 0.7), "yield_pct"] == 100
    assert (out / "summary.png").exists()
    # the block's own files are untouched
    assert sorted(p.name for p in (block / "analysis").iterdir()) == ["autosync_report.json", "final_sync_df.csv"]
