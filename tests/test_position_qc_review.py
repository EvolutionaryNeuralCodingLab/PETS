"""Position QC: proposed corrections, decisions, and the Block Annotator review panel."""

import json

import numpy as np
import pandas as pd
import pytest

from eye_tracking_system_tools.preprocessing import eye_position_qc as qc


def _params(n=40):
    f = np.arange(100, 100 + n)
    p = pd.DataFrame({"center_x": 50.0 + 0.1 * (f - 100), "center_y": 60.0,
                      "width": 20.0, "height": 18.0, "phi": 0.2}, index=pd.Index(f, name="eye_frame"))
    p.loc[110:112, ["center_x", "center_y"]] = [[90.0, 99.0]] * 3       # the bad fit
    p.loc[110:112, "phi"] = 1.5
    return p


def _events():
    return pd.DataFrame({"start_frame": [110, 130], "end_frame": [112, 131], "action": ["flagged", "kept_no_evidence"],
                         "jump_px": [40.0, 30.0], "min_points": [5, 11]})


def test_bridge_is_straight_line_from_neighbours_only():
    c = qc.bridge_segments(_events(), _params(), pad=3)
    assert set(c["segment_id"]) == {0}                       # only the flagged event
    inside = c[c["in_segment"]]
    assert inside["eye_frame"].tolist() == [110, 111, 112]
    # base 109 -> x 50.9, return 113 -> x 51.3: the bad 90.0 never enters
    np.testing.assert_allclose(inside["corr_center_x"], [51.0, 51.1, 51.2])
    np.testing.assert_allclose(inside["corr_center_y"], 60.0)
    np.testing.assert_allclose(inside["corr_phi"], 0.2)
    np.testing.assert_allclose(inside["orig_center_x"], 90.0)
    assert c["eye_frame"].min() == 107 and c["eye_frame"].max() == 115
    assert c.loc[~c["in_segment"], "corr_center_x"].isna().all()


def test_bridge_phi_takes_short_way_round():
    p = _params()
    p.loc[:109, "phi"] = 3.10
    p.loc[113:, "phi"] = 0.04                                  # 3.10 and 0.04 are 0.08 rad apart
    c = qc.bridge_segments(_events(), p, pad=0)
    phi = c["corr_phi"].to_numpy()
    d = np.minimum(np.abs(phi - 3.10), np.pi - np.abs(phi - 3.10))
    assert (d < 0.09).all()


def test_bridge_skips_segment_without_neighbours():
    p = _params().drop(index=[109])
    assert qc.bridge_segments(_events(), p).empty


def test_decisions_roundtrip_and_refuse_unknown(tmp_path):
    seg = qc.segment_table(_events())
    path = tmp_path / "d.csv"
    d = qc.read_decisions(path, seg)
    assert d["decision"].tolist() == ["pending"]
    d.loc[0, ["decision", "note"]] = ["corrected", "glint, 2"]
    qc.write_decisions(path, d)
    assert qc.read_decisions(path, seg).loc[0, "note"] == "glint, 2"
    d.loc[0, "decision"] = "maybe"
    with pytest.raises(ValueError):
        qc.write_decisions(path, d)


def test_apply_decisions_corrected_remove_original():
    p = _params()
    ev = pd.DataFrame({"start_frame": [110, 120], "end_frame": [112, 121], "action": ["flagged", "flagged"]})
    corr = qc.bridge_segments(ev, p)
    df = p.reset_index().rename(columns={"eye_frame": "L_eye_frame"})
    df["center_x_corrected"] = df["center_x"] + 2.0          # jitter offset of 2 px
    df["center_y_corrected"] = df["center_y"]
    df["ellipse_size"] = np.pi * df["width"] * df["height"]
    dec = pd.DataFrame({"segment_id": [0, 1], "decision": ["corrected", "remove"]})
    out, counts = qc.apply_decisions(df, "L_eye_frame", corr, dec)
    r = out.set_index("L_eye_frame")
    np.testing.assert_allclose(r.loc[110:112, "center_x"], [51.0, 51.1, 51.2])
    np.testing.assert_allclose(r.loc[110:112, "center_x_corrected"], [53.0, 53.1, 53.2])
    assert r.loc[120:121, ["center_x", "center_x_corrected", "width"]].isna().all().all()
    pd.testing.assert_frame_equal(r.drop(index=[110, 111, 112, 120, 121]),
                                  df.set_index("L_eye_frame").drop(index=[110, 111, 112, 120, 121]))
    assert counts["corrected"] == 1 and counts["remove"] == 1
    assert counts["frames_corrected"] == 3 and counts["frames_removed"] == 2
    keep, _ = qc.apply_decisions(df, "L_eye_frame", corr, dec.assign(decision="original"))
    pd.testing.assert_frame_equal(keep, df)


# ------------------------------------------------------------------ review panel

def _review_folder(tmp_path):
    ev = _events()
    seg = qc.segment_table(ev)
    corr = qc.bridge_segments(ev, _params(), pad=3)
    seg.to_csv(tmp_path / "position_qc_left_segments.csv", index=False)
    corr.to_csv(tmp_path / "position_qc_left_corrections.csv", index=False)
    (tmp_path / "position_qc_left_review.json").write_text(json.dumps({
        "block_path": str(tmp_path / "block"), "eye": "left", "frame_col": "L_eye_frame", "video": None,
        "segments": "position_qc_left_segments.csv", "corrections": "position_qc_left_corrections.csv",
        "decisions": "position_qc_left_decisions.csv"}))
    return tmp_path


def test_load_review_and_overlay_tables(tmp_path):
    from eye_tracking_system_tools.annotation.block_annotator.position_qc_review import load_review
    rv = load_review(_review_folder(tmp_path))
    assert rv.n == 1 and rv.eye == "left" and rv.decision(0) == "pending"
    orig, corr = rv.overlay_tables()
    assert orig["eye_frame"].tolist() == list(range(107, 116))
    assert corr["eye_frame"].tolist() == [110, 111, 112]
    assert list(corr.columns) == ["eye_frame", *qc.PARAM_COLS]
    assert rv.segment_frames(0, 10) == (100, 122)
    rv.set_decision(0, "remove")
    rv.save()
    assert load_review(tmp_path).decision(0) == "remove"


def test_timeline_index_for_frame():
    from eye_tracking_system_tools.annotation.block_annotator.position_qc_review import timeline_index_for_frame
    frames = np.array([np.nan, 5, 5, 6, 8, 9])
    assert timeline_index_for_frame(frames, 5) == 1
    assert timeline_index_for_frame(frames, 7) == 4           # missing: next frame there is
    assert timeline_index_for_frame(frames, 99) == 5


def test_extra_overlays_draw_both_ellipses():
    from eye_tracking_system_tools.annotation.block_annotator import video_widget as vw
    from eye_tracking_system_tools.annotation.block_annotator.position_qc_review import (
        CORR_COLOR, ORIG_COLOR, overlay_tables)
    corr = qc.bridge_segments(_events(), _params(), pad=3)
    orig, fix = overlay_tables(corr)
    img = np.zeros((160, 160, 3), np.uint8)
    out = vw.apply_display_transforms(img, frame_idx=111, extra_overlays=[
        (orig, "eye_frame", ORIG_COLOR), (fix, "eye_frame", CORR_COLOR)])
    assert (out == ORIG_COLOR).all(-1).any() and (out == CORR_COLOR).all(-1).any()
    outside = vw.apply_display_transforms(img, frame_idx=107, extra_overlays=[
        (orig, "eye_frame", ORIG_COLOR), (fix, "eye_frame", CORR_COLOR)])
    assert (outside == ORIG_COLOR).all(-1).any() and not (outside == CORR_COLOR).all(-1).any()


def test_panel_decides_steps_and_loops(qapp, tmp_path):
    from eye_tracking_system_tools.annotation.block_annotator.position_qc_review import (
        PositionQcPanel, load_review)
    ev = pd.DataFrame({"start_frame": [110, 120, 125], "end_frame": [111, 121, 126], "action": ["flagged"] * 3,
                       "jump_px": [5.0] * 3, "min_points": [6] * 3})
    seg = qc.segment_table(ev)
    corr = qc.bridge_segments(ev, _params())
    seg.to_csv(tmp_path / "s.csv", index=False)
    corr.to_csv(tmp_path / "c.csv", index=False)
    (tmp_path / "position_qc_left_review.json").write_text(json.dumps({
        "block_path": "x", "eye": "left", "frame_col": "L_eye_frame",
        "segments": "s.csv", "corrections": "c.csv", "decisions": "d.csv"}))
    panel = PositionQcPanel()
    seeks, loops = [], []
    panel.seek_frame.connect(seeks.append)
    panel.loop_changed.connect(loops.append)
    panel.set_review(load_review(tmp_path))
    assert seeks[-1] == 100 and loops[-1] == (100, 121)
    panel.decide("corrected")
    panel.step(+1)
    panel.decide("original")
    panel._list.setCurrentRow(0)
    panel.step(+1)                                     # skips decided #1
    assert panel.current_segment() == 2
    panel.save()
    d = pd.read_csv(tmp_path / "d.csv", keep_default_na=False)
    assert d["decision"].tolist() == ["corrected", "original", "pending"]


# ------------------------------------------------------------------ DLC points by likelihood

def _dlc_csv(path, n=5):
    parts = ["Pupil_1", "Pupil_2", "caudal_edge"]
    cols = pd.MultiIndex.from_tuples([("DLC_x", p, k) for p in parts for k in ("x", "y", "likelihood")],
                                     names=["scorer", "bodyparts", "coords"])
    data = np.zeros((n, 9))
    data[:, 0:3] = [20, 20, 0.95]
    data[:, 3:6] = [40, 40, 0.10]
    data[:, 6:9] = [60, 30, 0.50]
    pd.DataFrame(data, columns=cols).to_csv(path)
    return path


def test_read_keypoints_all_parts(tmp_path):
    names, X, Y, L = qc.read_keypoints(_dlc_csv(tmp_path / "d.csv"))
    assert names == ["Pupil_1", "Pupil_2", "caudal_edge"]
    assert X.shape == (5, 3) and L[0].tolist() == [0.95, 0.10, 0.50]


def test_likelihood_colours_and_filled_vs_ring(tmp_path):
    from eye_tracking_system_tools.annotation.block_annotator import video_widget as vw
    assert vw.likelihood_rgb(0.0) == vw.LOW_LIKELIHOOD_RGB
    assert vw.likelihood_rgb(1.0) == vw.HIGH_LIKELIHOOD_RGB
    assert vw.likelihood_rgb(float("nan")) == vw.LOW_LIKELIHOOD_RGB
    _, X, Y, L = qc.read_keypoints(_dlc_csv(tmp_path / "d.csv"))
    out = vw.apply_display_transforms(np.zeros((80, 80, 3), np.uint8), frame_idx=2, keypoints=(X, Y, L, 0.5))
    assert (out[20, 20] > 0).any()                 # 0.95 > cutoff: filled, centre painted
    assert not (out[40, 40] > 0).any()             # 0.10: ring, centre empty
    assert (out[40, 37] > 0).any()
    assert not (out[30, 60] > 0).any()             # 0.50 is not above 0.5: ring
    assert out is not None and vw.apply_display_transforms(
        np.zeros((80, 80, 3), np.uint8), frame_idx=99, keypoints=(X, Y, L, 0.5)).sum() == 0


def test_review_finds_dlc_and_cutoff_in_old_manifest(tmp_path):
    from eye_tracking_system_tools.annotation.block_annotator.position_qc_review import load_review
    folder = _review_folder(tmp_path)
    csv = _dlc_csv(tmp_path / "dlc.csv")
    (folder / "run_manifest.json").write_text(json.dumps({"counts": {"dlc_csv": str(csv), "threshold": 0.5}}))
    rv = load_review(folder)
    assert rv.dlc_csv == csv and rv.threshold == 0.5
    X, Y, L, cut = rv.keypoints()
    assert L.shape == (5, 3) and cut == 0.5


def test_original_ellipse_on_every_frame_when_run_saved_fit(tmp_path):
    from eye_tracking_system_tools.annotation.block_annotator.position_qc_review import load_review
    folder = _review_folder(tmp_path)
    meta = json.loads((folder / "position_qc_left_review.json").read_text())
    assert load_review(folder).overlay_tables()[0]["eye_frame"].max() == 115   # segment context only
    _params().reset_index().to_csv(folder / "position_qc_left_fit.csv", index=False)
    meta["fit"] = "position_qc_left_fit.csv"
    (folder / "position_qc_left_review.json").write_text(json.dumps(meta))
    orig, corr = load_review(folder).overlay_tables()
    assert orig["eye_frame"].tolist() == list(range(100, 140))
    assert list(orig.columns) == ["eye_frame", *qc.PARAM_COLS]
    assert corr["eye_frame"].tolist() == [110, 111, 112]


def test_ellipse_without_phi_is_drawn():
    """The pipeline leaves phi NaN for near-circles; the ellipse must still be drawn."""
    from eye_tracking_system_tools.annotation.block_annotator import video_widget as vw
    df = pd.DataFrame({"eye_frame": [3], "center_x": [40.0], "center_y": [40.0], "width": [15.0],
                       "height": [15.0], "phi": [np.nan]})
    out = vw.draw_ellipse_overlay(np.zeros((80, 80, 3), np.uint8), df, "eye_frame", 3)
    assert out.sum() > 0
    gone = vw.draw_ellipse_overlay(np.zeros((80, 80, 3), np.uint8), df.assign(width=np.nan), "eye_frame", 3)
    assert gone.sum() == 0
