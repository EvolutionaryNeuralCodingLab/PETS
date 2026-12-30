"""The eye movement finder, on movements whose size, start and end are known."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import known_movements
import old_detector_fingerprint as old
from eye_tracking_system_tools.analysis import eye_movements as em

S = em.Settings()
AT = 300  # the first moving video frame in the made-up traces


def trace(steps, *, way=0.0, noise=0.02, n=700, skip=(), repeat=(), lose=()):
    """A still eye with a little tracking noise, moving by ``steps`` (deg per video frame) from AT."""
    d = np.zeros(n)
    d[AT : AT + len(steps)] = steps
    path = np.cumsum(d)
    rng = np.random.default_rng(1)
    pos = np.outer(path, [np.cos(np.radians(way)), np.sin(np.radians(way))])
    pos += rng.normal(0, noise, (n, 2))
    pos[list(lose)] = np.nan
    video = np.arange(n)
    keep = np.sort(np.r_[np.setdiff1d(video, skip), np.array(repeat, int)])
    x = np.sin(np.radians(pos[keep])) * 100.0
    return pd.DataFrame(
        {
            "ms_axis": np.arange(len(keep)) * 16.0,
            "eye_frame": keep.astype(float),
            "k_phi": pos[keep, 0],
            "k_theta": pos[keep, 1],
            "center_x": 320 + x[:, 0],
            "center_y": 240 + x[:, 1],
        }
    )


def roles(samples, movement=0):
    return samples.loc[samples.movement == movement, "role"].tolist()


def test_one_frame_jump_has_its_whole_size():
    m, s = em.find_movements(trace([5]))
    assert len(m) == 1
    assert m.size_deg[0] == pytest.approx(5, abs=0.1)
    assert (m.before_row[0], m.start_row[0], m.end_row[0]) == (AT - 1, AT, AT)
    assert roles(s) == ["before", "fast"]
    assert s.crosses_up.tolist() == s.crosses_down.tolist() == [False, True]


def test_every_phase_is_labelled():
    m, s = em.find_movements(trace([0.3, 0.6, 3, 4, 0.6, 0.3], way=130))
    assert len(m) == 1
    assert roles(s) == ["before", *["buildup"] * 2, *["fast"] * 2, *["deceleration"] * 2]
    r = m.iloc[0]
    assert r.size_deg == pytest.approx(8.8, abs=0.1)
    assert r.direction_deg == pytest.approx(130, abs=1)
    assert (r.buildup_size_deg, r.fast_size_deg, r.deceleration_size_deg) == pytest.approx(
        (0.9, 7, 0.9), abs=0.1
    )
    assert (r.cross_up_row, r.cross_down_row) == (AT + 2, AT + 3)
    assert not r.buildup_limited and not r.deceleration_limited
    assert r.duration_ms == pytest.approx(6 * 16)


def test_a_long_ending_belongs_to_the_movement():
    x = trace([3, 3, 0.7, 0.6, 0.5, 0.5, 0.4])
    m, _ = em.find_movements(x)
    assert len(m) == 1 and m.deceleration_frames[0] == 5
    assert m.size_deg[0] == pytest.approx(8.7, abs=0.1)
    # with a limit, the table says that the limit cut it
    m, _ = em.find_movements(x, em.Settings(max_deceleration_frames=2))
    assert m.deceleration_limited[0]
    assert len(m) == 2 and m.continues_last.tolist() == [False, True]


def test_a_fixed_lower_speed_limit_shortens_the_ending():
    x = trace([3, 3, 0.7, 0.5, 0.2, 0.15])
    assert em.find_movements(x)[0].deceleration_frames[0] == 4
    m, _ = em.find_movements(x, em.Settings(least_speed_deg_s=20.0))
    assert m.deceleration_frames[0] == 2


def test_slow_step_the_other_way_is_not_buildup():
    _, s = em.find_movements(trace([-0.4, 4, 4]))
    assert roles(s) == ["before", "fast", "fast"]


def test_turn_cuts_and_the_cut_is_not_a_crossing():
    m, s = em.find_movements(trace([4, 4, -3, -3]))
    assert m.size_deg.tolist() == pytest.approx([8, 6], abs=0.1)
    assert m.cut_end.tolist() == [True, False] and m.cut_start.tolist() == [False, True]
    assert s.crosses_up.sum() == s.crosses_down.sum() == 1
    assert m.before_row[1] == m.end_row[0]


def test_one_slow_frame_is_joined_two_are_not():
    m, s = em.find_movements(trace([4, 0.5, 4]))
    assert len(m) == 1 and roles(s) == ["before", "fast", "dip", "fast"]
    assert m.size_deg[0] == pytest.approx(8.5, abs=0.1)
    assert s.crosses_up.sum() == s.crosses_down.sum() == 2
    assert len(em.find_movements(trace([4, 0, 0, 4]))[0]) == 2
    assert len(em.find_movements(trace([4, 0, -4]))[0]) == 2  # other way: never joined


def test_a_skipped_video_frame_does_not_double_the_speed():
    slow = [0.5] * 6  # 31 deg/s; over a skipped frame the step is 1 deg
    m, _ = em.find_movements(trace(slow, skip=[AT + 2]))
    assert len(m) == 1 and not m.crosses_threshold[0]
    assert m.size_deg[0] == pytest.approx(3, abs=0.15)


def test_a_repeated_video_frame_does_not_split_a_movement():
    m, _ = em.find_movements(trace([3, 3, 3, 3], repeat=[AT + 1]))
    assert len(m) == 1
    assert m.size_deg[0] == pytest.approx(12, abs=0.1)


@pytest.mark.parametrize("speed", [0.6, 0.4, 0.2])
def test_slow_drift_is_found_once_and_never_fast(speed):
    n = int(round(3 / speed))
    m, s = em.find_movements(trace([speed] * n, way=-60))
    assert len(m) == 1 and not m.crosses_threshold[0]
    assert set(roles(s)[1:]) == {"slow"}
    assert m.size_deg[0] == pytest.approx(speed * n, rel=0.05)
    assert abs(m.start_row[0] - AT) <= 1 and abs(m.end_row[0] - (AT + n - 1)) <= 1


def test_a_movement_never_crosses_lost_frames():
    m, s = em.find_movements(trace([3] * 7, lose=[AT + 2, AT + 3]))
    assert s.phi_deg.notna().all() and not m.interpolated.any()
    assert (m.end_row < AT + 2).sum() == 1
    assert m.frames_from_gap_after[0] == 1
    assert em.set_aside(m).quality.tolist() == ["artifact"] * 2


def test_one_lost_frame_is_filled_and_the_movement_tagged():
    m, s = em.find_movements(trace([0.5, 3, 3, 3, 3, 0.5], lose=[AT + 2]))
    assert len(m) == 1 and m.interpolated[0] and not m.top_speed_measured[0]
    assert m.size_deg[0] == pytest.approx(13, abs=0.1)
    assert roles(s) == ["before", "buildup", *["fast"] * 4, "deceleration"]
    assert s.row[s.filled].tolist() == [AT + 2] and s.phi_deg.notna().all()
    assert s.crosses_up.sum() == s.crosses_down.sum() == 1
    assert em.set_aside(m).counted[0]


def test_a_filled_frame_halves_the_speed_of_a_one_frame_jump():
    m, _ = em.find_movements(trace([6], lose=[AT]))
    assert m.size_deg[0] == pytest.approx(6, abs=0.1) and m.interpolated[0]
    assert m.top_speed_deg_s[0] == pytest.approx(3 / 0.016, rel=0.03)  # why it is not trusted


@pytest.mark.parametrize("lost", [AT - 1, AT + 1])
def test_a_filled_frame_at_either_end_tags_it_too(lost):
    m, _ = em.find_movements(trace([4, 4], lose=[lost]))
    assert len(m) == 1 and m.interpolated[0] and em.set_aside(m).counted[0]
    assert m.size_deg[0] == pytest.approx(8, abs=0.1)


def test_a_still_eye_that_loses_a_frame_has_not_moved():
    assert len(em.find_movements(trace([0, 0, 0], lose=[AT + 1]))[0]) == 0
    m, _ = em.find_movements(trace([4, 4], lose=[AT + 30]))
    assert len(m) == 1 and not m.interpolated[0] and m.top_speed_measured[0]


def test_filling_uses_real_video_time():
    """The lost frame has no video frame number either, and the video skips one just after."""
    x = trace([3, 3, 3, 3], lose=[AT + 1], skip=[AT + 2])
    x.loc[x.eye_frame == AT + 1, "eye_frame"] = np.nan
    m, s = em.find_movements(x)
    assert len(m) == 1 and m.interpolated[0] and m.size_deg[0] == pytest.approx(12, abs=0.1)
    assert m.top_speed_deg_s[0] == pytest.approx(3 / 0.016, rel=0.05)


def test_two_lost_frames_are_not_filled_unless_asked():
    x = trace([3] * 6, lose=[AT + 2, AT + 3])
    assert not em.find_movements(x)[0].interpolated.any()
    m, _ = em.find_movements(x, em.Settings(fill_lost_frames=2))
    assert len(m) == 1 and m.size_deg[0] == pytest.approx(18, abs=0.1)


@pytest.mark.parametrize("away, quality", [(1, "artifact"), (2, "good")])
def test_only_what_touches_a_longer_gap_is_set_aside(away, quality):
    for lost in (AT - 1 - away, AT + 1 + away):
        m = em.set_aside(em.find_movements(trace([4, 4], lose=[lost, lost + (1 if lost > AT else -1)]))[0])
        assert m.quality.tolist() == [quality]


def test_a_filled_movement_beside_a_longer_gap_is_still_set_aside():
    m = em.set_aside(em.find_movements(trace([3, 3, 3, 3], lose=[AT + 1, AT + 4, AT + 5]))[0])
    assert m.interpolated[0] and m.quality[0] == "artifact"


def test_a_jump_of_the_pupil_size_is_suspect():
    x = trace([4, 4]).assign(pupil_diameter=30.0)
    assert em.set_aside(em.find_movements(x)[0]).quality[0] == "good"
    x.loc[AT + 1 :, "pupil_diameter"] = 33.0
    m = em.set_aside(em.find_movements(x)[0])
    assert m.quality[0] == "suspect" and m.reason[0] == "pupil size jumps"


def test_a_tracking_hop_is_suspect_both_ways():
    m = em.set_aside(em.find_movements(trace([4, -4]))[0])
    assert m.quality.tolist() == ["suspect"] * 2
    m = em.set_aside(em.find_movements(trace([4, -1.5]))[0])  # mostly stays: a real jump
    assert m.quality[0] == "good"


def test_small_ones_stay_in_the_table_and_out_of_the_counts():
    m = em.set_aside(em.find_movements(trace([0.9]))[0])
    assert m.quality.tolist() == ["small"] and not m.counted[0]
    assert em.set_aside(m, em.Settings(trust_limit_fast_deg=0.5)).counted[0]  # no new finding needed


def test_a_small_fast_one_needs_more_size_than_a_slow_one():
    fast = em.set_aside(em.find_movements(trace([1.2]))[0])
    slow = em.set_aside(em.find_movements(trace([0.4] * 3))[0])
    assert fast.quality.tolist() == ["small"] and slow.quality.tolist() == ["good"]


def test_a_still_eye_gives_two_empty_tables():
    m, s = em.find_movements(trace([]))
    assert len(m) == len(s) == 0


def test_the_trace_is_not_changed_and_the_scale_is_read_back():
    x = trace([5, 5])
    y = x.copy()
    m, _ = em.find_movements(x)
    pd.testing.assert_frame_equal(x, y)
    assert m.pixels_per_radian[0] == pytest.approx(100, rel=1e-6)


def test_settings_file(tmp_path):
    assert em.load_settings() == S  # the file and the code say the same
    bad = tmp_path / "x.yaml"
    bad.write_text("fast_threshold: 1\n")
    with pytest.raises(ValueError, match="fast_threshold"):
        em.load_settings(bad)


# --- on the sample blocks ---------------------------------------------------


@pytest.fixture(scope="module", params=list(old.BLOCKS))
def block(request):
    if not (old.block_path(request.param) / "analysis").is_dir():
        pytest.skip("sample block is not on this computer")
    return request.param, old.detect(request.param)


def test_every_fast_frame_is_in_exactly_one_movement(block):
    _, r = block
    m, s = em.find_block_movements(r.left, r.right)
    inside = s[s.role != "before"]
    assert not inside.duplicated(["eye", "row"]).any()
    for eye, x in (("L", r.left), ("R", r.right)):
        t = em._Steps(x, S)
        mine = inside[inside.eye == eye]
        assert set(mine.row[mine.role == "fast"]) == set(t.row[t.fast])
        assert not np.isin(mine.row, t.row[t.missing]).any()
        assert not (mine.speed_deg_s[mine.role != "fast"] > S.fast_deg_per_s).any()
    # the two tables agree on every size
    ends = s.groupby(["eye", "movement"])[["phi_deg", "theta_deg"]].agg(["first", "last"])
    size = np.hypot(
        ends["phi_deg", "last"] - ends["phi_deg", "first"],
        ends["theta_deg", "last"] - ends["theta_deg", "first"],
    )
    assert np.allclose(size.to_numpy(), m.size_deg.to_numpy())


def test_known_movements_in_quiet_recordings(block):
    """Real noise and frame timing: right count, start within 1 frame, size within 5%."""
    fast = ["one-frame jump 1-2 deg", "saccade 2-15 deg, smooth", "slow buildup, 2 frames",
            "slow end, 2 frames", "slow end, 5 frames", "one slow frame inside", "out and back"]
    z = known_movements.table(block[0], S, names=[*fast, "drift 25 deg/s"], most=80)
    assert (z.found == 1).all()
    assert z.per_true.between(0.95, 1.1).all(), z
    assert (z.start_within_1 >= 0.9).all(), z
    assert z.size_median.between(0.95, 1.05).all(), z
