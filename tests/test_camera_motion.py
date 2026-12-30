"""The camera's motion is measured on the skin and taken out, whatever the pupil does."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import pytest

from eye_tracking_system_tools.analysis import camera_motion as cm

N, EYE = 140, (320.0, 240.0)


def shake():
    """Where the picture stands: jolts of one and two frames, and a slow drift."""
    p = np.zeros((N, 2))
    p[40] = (6, -4)
    p[70:72] = (-5, 3)
    p[90:] += (3, 7)
    return p


@pytest.fixture(scope="module")
def film(tmp_path_factory):
    """Textured skin that moves with the camera, and a dark pupil that also moves by itself."""
    rng = np.random.default_rng(0)
    skin = cv2.GaussianBlur(rng.random((560, 720)).astype(np.float32), (0, 0), 3)
    skin = cv2.normalize(skin, None, 60, 230, cv2.NORM_MINMAX)
    pupil = np.array(EYE) + np.c_[25.0 * (np.arange(N) >= 55), np.zeros(N)] - [60, 0]
    path = tmp_path_factory.mktemp("film") / "eye.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 60, (640, 480))
    for at, c in zip(shake(), pupil + shake()):
        im = cv2.warpAffine(skin, np.float32([[1, 0, at[0] - 40], [0, 1, at[1] - 40]]), (640, 480))
        cv2.circle(im, (int(round(c[0])), int(round(c[1]))), 35, 10, -1)
        out.write(cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_GRAY2BGR))
    out.release()
    return path, pupil + shake()


def report():
    """As the block's shake report has it: rows first, the correction's sign, one frame late."""
    return dict(x_displacement=list(-shake()[1:, 1]), y_displacement=list(-shake()[1:, 0]))


def test_the_skin_gives_the_cameras_motion_and_not_the_pupils(film):
    steps = cm.skin_steps(film[0], EYE, 130, workers=1)
    assert len(steps) == N and np.flatnonzero(~steps.measured).tolist() == [0]
    true = np.diff(shake(), axis=0)
    assert np.abs(steps[["right", "down"]].to_numpy()[1:] - true).max() < 0.2


def test_a_jolt_that_bends_the_picture_is_read_at_the_eyes_height():
    """Each row is seen a little later than the one above it, so it has moved a little further."""
    rng = np.random.default_rng(0)
    skin = cv2.GaussianBlur(rng.random((480, 640)).astype(np.float32), (0, 0), 4)
    skin = cv2.normalize(skin, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    points = cv2.goodFeaturesToTrack(skin, 160, 0.01, 18)
    y, x = np.mgrid[0:480, 0:640].astype(np.float32)
    right = 12 - 9 * y / 480
    bent = cv2.remap(skin, x - right, y + 4, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    eye = np.float32([300, 180])
    found = cm._bent_motion(skin, bent, points, eye)
    assert found[2] > 0.9
    assert np.hypot(found[0] - (12 - 9 * 180 / 480), found[1] + 4) < 0.3
    whole = cm._whole_motion(skin, bent, points, eye)
    assert whole is None or whole[2] < cm.LEAST_AGREE[cm.WHOLE]
    noise = rng.integers(0, 255, skin.shape).astype(np.uint8)
    found = cm._bent_motion(skin, noise, points, eye)
    assert found is None or found[2] < cm.LEAST_AGREE[cm.BENT]


def test_lids_that_move_with_the_eye_are_not_the_camera(tmp_path):
    """The skin near the eye follows it, less and less with distance; the camera stands still."""
    rng = np.random.default_rng(0)
    skin = cv2.GaussianBlur(rng.random((480, 640)).astype(np.float32), (0, 0), 3)
    skin = cv2.normalize(skin, None, 30, 230, cv2.NORM_MINMAX)
    y, x = np.mgrid[0:480, 0:640].astype(np.float32)
    share = np.clip((200 - np.hypot(x - EYE[0], y - EYE[1])) / 90, 0, 1)
    out = cv2.VideoWriter(str(tmp_path / "a.avi"), cv2.VideoWriter_fourcc(*"MJPG"), 60, (640, 480))
    for right in [0, 0, 6, 12, 18, 18]:
        im = cv2.remap(skin, x - share * np.float32(right), y, cv2.INTER_LINEAR)
        out.write(cv2.cvtColor(im.astype(np.uint8), cv2.COLOR_GRAY2BGR))
    out.release()
    steps = cm.skin_steps(tmp_path / "a.avi", EYE, cm.KEEP_OUT_PX, workers=1)
    assert np.abs(steps[["right", "down"]].to_numpy()[1:]).max() < 0.1


def test_the_parts_of_a_video_fit_together(film):
    side = ["right", "down"]
    one, many = (cm.skin_steps(film[0], EYE, 130, workers=w) for w in (1, 2))
    assert np.nanmax(np.abs((one[side] - many[side]).to_numpy())) < 0.2


def test_the_report_holds_the_skins_path_in_place(film):
    steps = cm.skin_steps(film[0], EYE, 130, workers=1)
    assert np.abs(cm.picture_position(steps, report()) - shake()).max() < 0.3
    with pytest.raises(ValueError, match="entries"):
        cm.picture_position(steps, dict(x_displacement=[0] * 50, y_displacement=[0] * 50))


def test_every_step_is_the_skins_own():
    """A slow drift, reported in whole pixels: the report's steps must not get into the trace."""
    n = 6000
    rng = np.random.default_rng(2)
    true = np.c_[3 * np.sin(np.arange(n) / 300), np.arange(n) / 1000.0]
    true[2000:] += (12, -5)  # the camera is pushed, and stays there
    step = np.diff(true, axis=0, prepend=true[:1]) + rng.normal(0, 0.02, (n, 2))
    whole = np.round(true[1:] + rng.normal(0, 0.4, (n - 1, 2)))
    steps = pd.DataFrame(step, columns=["right", "down"]).assign(measured=True)
    r = dict(x_displacement=-whole[:, 1], y_displacement=-whole[:, 0])
    p = cm.picture_position(steps, r)
    assert np.abs(np.diff(p, axis=0) - step[1:]).max() < 0.05
    assert np.abs(p - true)[200:-200].max() < 1.0  # and it has not wandered off


def test_which_way_round_a_table_is(film):
    path, centre = film
    t = pd.DataFrame(dict(f=np.arange(N) * 1.0, center_x=centre[:, 0], center_y=centre[:, 1], width=35.0, height=35.0))
    assert not cm.table_is_mirrored(path, t, "f")
    assert cm.table_is_mirrored(path, t.assign(center_x=639 - t.center_x), "f")


def test_the_frames_of_an_unmeasured_step_are_lost_in_the_trace(film):
    path, centre = film
    table = pd.DataFrame(dict(f=np.arange(N) * 1.0, center_x=centre[:, 0], center_y=centre[:, 1], center_x_corrected=centre[:, 0], center_y_corrected=centre[:, 1], width=35.0, height=35.0))
    trace = pd.DataFrame(dict(eye_frame=np.arange(N) * 1.0, center_x=centre[:, 0], center_y=centre[:, 1], ratio2=0.9))
    trace["k_phi"] = np.degrees(np.arcsin((centre[:, 0] - EYE[0]) / 200))
    trace["k_theta"] = np.degrees(np.arcsin((centre[:, 1] - EYE[1]) / 200 / np.cos(np.radians(trace.k_phi))))
    steps = pd.DataFrame(np.diff(shake(), axis=0, prepend=[[0, 0]]), columns=["right", "down"]).assign(measured=True)
    steps.loc[[0, 100], "measured"] = False
    steps.loc[100, "right"] = 80.0  # what a frame that cannot be followed may well say
    clean, out = cm.clean_trace(trace, table, "f", path, report(), steps=steps)
    assert np.flatnonzero(clean.k_phi.isna()).tolist() == [99, 100] and not out.attrs["mirrored"]


def test_a_table_without_corrected_centres_gets_the_ones_it_was_exported_with():
    n = 60
    push = np.where(np.arange(n - 1) >= 30, 7.0, 0.0)
    r = dict(x_displacement=push, y_displacement=-push)
    t = pd.DataFrame(dict(f=[np.nan, *np.arange(1.0, n)], center_x=100.0, center_y=80.0))
    out = cm.with_stored_correction(t, "f", r)
    assert out.center_x_corrected[29] == 100 and out.center_x_corrected[30] == 107
    assert out.center_y_corrected[30] == 73
    assert np.flatnonzero(out.center_x_corrected.isna()).tolist() == [0, n - 1]
    assert "center_x_corrected" not in t


@pytest.mark.parametrize("mirrored", [False, True])
@pytest.mark.parametrize("turned", [0.0, 30.0, 180.0])
def test_only_the_eyes_own_movement_is_left(mirrored, turned):
    rng = np.random.default_rng(1)
    eye = np.radians(np.cumsum(rng.normal(0, 0.8, (N, 2)), axis=0))
    ball, ref = 100.0, np.array(EYE)
    looks = np.c_[np.sin(eye[:, 0]), np.cos(eye[:, 0]) * np.sin(eye[:, 1])]
    side = np.array([-1.0, 1.0]) if mirrored else np.ones(2)
    a = np.radians(turned)
    turn = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
    raw = ref + (looks * ball) @ turn.T + shake() * side  # the table is turned to make the trace
    wrong = raw - shake()[:, ::-1] * side  # a correction with its axes exchanged
    table = pd.DataFrame(np.c_[np.arange(N), raw, wrong], columns=["f", "center_x", "center_y", "center_x_corrected", "center_y_corrected"])
    # the trace as it was made from that table, about a reference where the usual place agrees
    centre = (wrong - ref) @ turn
    centre += np.median((looks * ball) - centre, axis=0)
    with np.errstate(invalid="ignore"):
        phi = np.arcsin(centre[:, 0] / ball)
        theta = np.arcsin(centre[:, 1] / (np.cos(phi) * ball))
    trace = pd.DataFrame(dict(eye_frame=np.arange(N) * 1.0, center_x=centre[:, 0], center_y=centre[:, 1], k_phi=np.degrees(phi), k_theta=np.degrees(theta), ratio2=np.sqrt(np.clip(1 - np.sum(looks**2, 1), 0, 1))))
    before = trace.copy()
    out = cm.remove_camera_motion(trace, table, "f", shake(), mirrored)
    left = out[["center_x", "center_y"]].to_numpy() - looks * ball
    assert np.ptp(left, axis=0).max() < 1e-6
    pd.testing.assert_frame_equal(trace, before)
    with pytest.raises(ValueError, match="not made from"):
        cm.remove_camera_motion(trace.assign(center_x=trace.center_x + rng.normal(0, 5, N)), table, "f", shake(), mirrored)
