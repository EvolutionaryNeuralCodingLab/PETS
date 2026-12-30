"""Take the eye camera's motion against the head out of an eye trace.

The pupil's place in the picture changes when the eye turns, and also when the camera shakes.
The shake is measured on the skin around the eye, frame to frame (``skin_steps``). Those steps
are added up, and so are their small errors, so the sum slowly wanders off. The block's shake
report does not wander, but it counts whole pixels. So every step is the skin's, and the report
only holds the sum in place, over seconds (``picture_position``).

``remove_camera_motion`` *replaces* the correction already in a block's tables: it starts from
the raw pupil centre, and makes the Kerr angles again with the same reference point. Nothing in
the block is changed.
"""

from __future__ import annotations

from multiprocessing import get_context
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.ndimage import median_filter, uniform_filter1d
from scipy.signal import medfilt

from eye_tracking_system_tools.analysis.eye_movements import pixels_per_radian

SLOW_FRAMES = 121  # about 2 s
# The lids and the skin near them move with the eye: out to 160 to 210 px from the pupil in six
# eyes of three animals, in pictures of 640 x 480. Taken for camera motion, they made saccades
# 8 to 12% too small. Farther out the skin stands still.
KEEP_OUT_PX = 200.0
# Usually one motion (shift, turn, zoom) fits the whole picture to within half a pixel. In a jolt
# it does not: the camera reads the picture row by row, so the top and the bottom are seen at
# different moments and shift by different amounts. Such a frame gets a second look, with larger
# windows and a shift that changes along the picture's height.
WHOLE, BENT = 0.5, 1.5  # px: points this close to the shared motion agree with it
SECOND_LOOK_UNDER = 0.6  # share of points agreeing in the first look
LEAST_AGREE = {WHOLE: 0.3, BENT: 0.5}  # a smaller share is no measurement


# --- measuring -------------------------------------------------------------


def _follow(before, now, points, eye, window, most_off):
    """The points that can be followed there and back: where they were and are, from the eye."""
    lk = dict(winSize=(window, window), maxLevel=3, criteria=(3, 30, 0.01))
    there, a, _ = cv2.calcOpticalFlowPyrLK(before, now, points, None, **lk)
    back, b, _ = cv2.calcOpticalFlowPyrLK(now, before, there, None, **lk)
    off = np.linalg.norm((back - points).reshape(-1, 2), axis=1)
    good = (a.ravel() == 1) & (b.ravel() == 1) & (off < most_off)
    return [(z.reshape(-1, 2)[good] - eye).astype(np.float32) for z in (points, there)]


def _whole_motion(before, now, points, eye) -> list[float] | None:
    """Step right, step down, share agreeing, points, tolerance: one motion for the picture."""
    p, q = _follow(before, now, points, eye, 25, 0.7)
    if len(p) < 12:
        return None
    m, _ = cv2.estimateAffinePartial2D(
        p, q, method=cv2.RANSAC, ransacReprojThreshold=WHOLE, maxIters=300
    )
    if m is None:
        return None
    left = np.linalg.norm(p @ m[:, :2].T + m[:, 2] - q, axis=1)
    return [*m[:, 2], (left < WHOLE).mean(), len(p), WHOLE]


def _bent_motion(before, now, points, eye) -> list[float] | None:
    """The same, for a picture bent by a jolt, read at the height of the eye."""
    p, q = _follow(before, now, points, eye, 45, 2.8)
    if len(p) < 20:
        return None
    x, y, shift = p[:, 0] / 320.0, p[:, 1] / 240.0, q - p
    shape, weight = np.c_[np.ones(len(p)), y, y**2, x], np.ones(len(p))
    for _ in range(25):  # points that disagree count less and less
        fit = np.linalg.lstsq(shape * weight[:, None], shift * weight[:, None], rcond=None)[0]
        left = np.linalg.norm(shift - shape @ fit, axis=1)
        weight = 1.0 / np.sqrt(1.0 + left**2)
    return [*fit[0], (left < BENT).mean(), len(p), BENT]


def _skin_part(job) -> np.ndarray:
    """Frames ``first`` to ``last - 1``, a row each, as ``_whole_motion`` gives it."""
    path, first, last, eye, keep_out = job
    cv2.setNumThreads(1)
    video = cv2.VideoCapture(path)
    video.set(cv2.CAP_PROP_POS_FRAMES, max(first - 1, 0))
    before = video.read()[1][..., 0] if first else None
    out, points, mask = np.full((last - first, 5), np.nan), None, None
    for k in range(first, last):
        ok, now = video.read()
        if not ok:
            break
        now = now[..., 0]
        if mask is None:
            mask = np.zeros(now.shape, np.uint8)
            mask[12:-12, 12:-12] = 255
            cv2.circle(mask, (int(eye[0]), int(eye[1])), int(keep_out), 0, -1)
        if before is not None:
            if points is None or k % 50 == 0:
                points = cv2.goodFeaturesToTrack(before, 160, 0.01, 18, mask=mask)
            if points is not None and len(points) >= 12:
                found = _whole_motion(before, now, points, eye)
                if found is None or found[2] < SECOND_LOOK_UNDER:
                    again = _bent_motion(before, now, points, eye)
                    if again is not None and again[2] >= LEAST_AGREE[BENT]:
                        found = again
                if found is not None:
                    out[k - first] = found
        before = now
    return out


def skin_steps(video: Path | str, eye_xy, keep_out: float, workers: int = 4) -> pd.DataFrame:
    """The picture's motion from each video frame to the next, read at the eye's usual place.

    ``eye_xy`` and ``keep_out`` (px, in the video) say where the eye and its lids are, which are
    left out. One row per video frame: ``right``, ``down`` (px since the frame before), ``agree``
    (share of points that agree with this motion), ``points``, ``within`` (px: what counted as
    agreeing) and ``measured`` (enough of them agree; if not, the step is worth nothing).
    """
    n = int(cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FRAME_COUNT))
    cuts = np.unique(np.linspace(0, n, max(6 * workers, 1) + 1).astype(int))
    eye = np.float32(eye_xy)
    jobs = [(str(video), int(a), int(b), eye, keep_out) for a, b in zip(cuts[:-1], cuts[1:])]
    if workers > 1:
        with get_context("spawn").Pool(workers) as pool:
            parts = pool.map(_skin_part, jobs, chunksize=1)
    else:
        parts = [_skin_part(j) for j in jobs]
    steps = pd.DataFrame(np.vstack(parts), columns=["right", "down", "agree", "points", "within"])
    return steps.assign(measured=steps["agree"] >= steps["within"].map(LEAST_AGREE))


def table_is_mirrored(video: Path | str, table: pd.DataFrame, frame_column: str) -> bool:
    """Whether the table counts x from the other side of the picture, as older tables do.

    The pupil is darker than what is just around it, even in a hazy eye. So compare the two at
    the tracked centre and at its mirror image, and let the frames vote.
    """
    d = table.dropna(subset=[frame_column, "center_x", "center_y", "width", "height"])
    d = d.iloc[np.unique(np.linspace(0, len(d) - 1, 120).astype(int))]
    cap, votes = cv2.VideoCapture(str(video)), []
    for f, x, y, w, h in d[[frame_column, "center_x", "center_y", "width", "height"]].to_numpy(float):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(f))
        ok, im = cap.read()
        if not ok:
            continue
        im = im[..., 0].astype(float)
        row, column = np.mgrid[: im.shape[0], : im.shape[1]]
        darker = []
        for cx in (x, im.shape[1] - 1 - x):
            away = np.hypot(column - cx, row - y) / min(w, h)
            around, inside = im[(away > 1.25) & (away < 1.7)], im[away < 0.75]
            darker.append(around.mean() - inside.mean() if around.size and inside.size else -np.inf)
        votes.append(darker[1] > darker[0])
    share = float(np.mean(votes)) if votes else 0.5
    if 0.2 < share < 0.8:
        raise ValueError(f"{video}: cannot tell which way the table is ({share:.0%} say mirrored)")
    return share >= 0.8


def picture_position(steps: pd.DataFrame, report: dict | None) -> np.ndarray:
    """Where the picture stands in each video frame, (n, 2) px right and down.

    ``report``: one eye of ``jitter_report_dict.pkl``. It counts rows first, so its
    ``y_displacement`` is sideways; its signs are those of the correction; and its entry k is
    video frame k + 1. Without it, whatever is slower than ``SLOW_FRAMES`` stays in the trace.

    What is added to the skin's own path may only change slowly. A median alone would not do:
    it jumps, and each jump would look like a small eye movement.
    """
    skin = np.cumsum(steps[["right", "down"]].where(steps["measured"], 0.0).to_numpy(float), axis=0)
    n = len(skin)
    if report is None:
        return skin - _slow(skin)
    slow = -np.c_[report["y_displacement"], report["x_displacement"]].astype(float)
    if not 0 <= n - len(slow) <= 2:
        raise ValueError(f"the shake report has {len(slow)} entries for {n} video frames")
    slow = np.vstack([np.zeros((1, 2)), slow, np.repeat(slow[-1:], 2, axis=0)])[:n]
    return skin + _slow(slow - skin)


def _slow(path: np.ndarray) -> np.ndarray:
    """A path's slow part: single jolts ignored by the median, no jumps thanks to the mean."""
    usual = median_filter(path, size=(SLOW_FRAMES, 1), mode="nearest")
    return uniform_filter1d(usual, SLOW_FRAMES, axis=0, mode="nearest")


# --- applying --------------------------------------------------------------


def with_stored_correction(table: pd.DataFrame, frame_column: str, report: dict) -> pd.DataFrame:
    """The table with the corrected centres it was exported with, for blocks that did not keep them.

    Made as ``BlockSync.correct_jitter`` made them before 2026-12-29: axes exchanged, entry k on
    frame k, 13-frame median. ``remove_camera_motion`` then checks them against the trace.
    """
    frame = table[frame_column].to_numpy(float)
    out = table.copy()
    for axis in "xy":
        moved = medfilt(np.asarray(report[f"{axis}_displacement"], float), 13)
        there = np.isfinite(frame) & (frame < len(moved))
        add = np.full(len(frame), np.nan)
        add[there] = moved[frame[there].astype(int)]
        out[f"center_{axis}_corrected"] = out[f"center_{axis}"] + add
    return out


def remove_camera_motion(
    trace: pd.DataFrame, table: pd.DataFrame, frame_column: str, position: np.ndarray, mirrored: bool
) -> pd.DataFrame:
    """The trace with the block's shake correction replaced by ``position``.

    ``table``: the block's ``le_df`` / ``re_df``, with raw and corrected centres. The trace may
    be turned against it (rotation correction); the change is then turned the same way. The
    trace keeps its usual place, so its Kerr reference point still holds.
    """
    frame = trace["eye_frame"].to_numpy(float)
    d = table.dropna(subset=[frame_column]).drop_duplicates(frame_column).set_index(frame_column)
    old = d[["center_x_corrected", "center_y_corrected"]].reindex(frame).to_numpy(float)
    raw = d[["center_x", "center_y"]].reindex(frame).to_numpy(float)
    moved = position * [-1.0, 1.0] if mirrored else position
    at = np.clip(np.nan_to_num(frame), 0, len(moved) - 1).astype(int)
    change = raw - moved[at] - old

    now = trace[["center_x", "center_y"]].to_numpy(float)
    ok = np.isfinite(old).all(axis=1) & np.isfinite(now).all(axis=1)
    a, b = old[ok] - old[ok].mean(axis=0), now[ok] - now[ok].mean(axis=0)
    u, _, vt = np.linalg.svd(a.T @ b)
    turn = u @ vt
    if np.median(np.hypot(*(a @ turn - b).T)) > 0.5:
        raise ValueError("the trace was not made from this table's corrected centres")
    new = now + (change - np.nanmedian(change[ok], axis=0)) @ turn
    return _kerr_again(trace, new)


def _kerr_again(trace: pd.DataFrame, centre: np.ndarray) -> pd.DataFrame:
    """Kerr angles as ``BlockSync.kerr`` makes them, with the trace's own reference point."""
    f = pixels_per_radian(trace)
    phi, theta = np.radians(trace["k_phi"].to_numpy(float)), np.radians(trace["k_theta"].to_numpy(float))
    x0 = np.nanmedian(trace["center_x"].to_numpy(float) - f * np.sin(phi))
    y0 = np.nanmedian(trace["center_y"].to_numpy(float) - f * np.cos(phi) * np.sin(theta))
    dx, dy, w = centre[:, 0] - x0, centre[:, 1] - y0, trace["ratio2"].to_numpy(float)
    ok = np.isfinite(w) & np.isfinite(dx)
    scale = np.sum(np.sqrt(1 - w[ok] ** 2) * np.hypot(dx[ok], dy[ok])) / np.sum(1 - w[ok] ** 2)
    with np.errstate(invalid="ignore"):
        phi = np.arcsin(dx / scale)
        theta = np.arcsin(dy / (np.cos(phi) * scale))
    return trace.assign(
        center_x=centre[:, 0], center_y=centre[:, 1], k_phi=np.degrees(phi), k_theta=np.degrees(theta)
    )


def clean_trace(
    trace: pd.DataFrame,
    table: pd.DataFrame,
    frame_column: str,
    video: Path | str,
    report: dict | None,
    workers: int = 4,
    steps: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Everything in one go: ``(cleaned trace, steps)``.

    ``steps`` is what ``skin_steps`` gives, with ``x`` and ``y``: the picture's place in each
    video frame, in the table's own direction. ``steps.attrs["mirrored"]`` says whether that
    direction is the video's or its mirror image. The two frames of a step that could
    not be measured are lost frames in the cleaned trace. Give ``steps`` back to skip the measuring,
    which takes about a minute.
    """
    if "center_x_corrected" not in table and report is not None:
        table = with_stored_correction(table, frame_column, report)
    mirrored = table_is_mirrored(video, table, frame_column)
    if steps is None:
        x, y = table[["center_x", "center_y"]].median()
        if mirrored:  # find the eye in the video, not in the table
            x = cv2.VideoCapture(str(video)).get(cv2.CAP_PROP_FRAME_WIDTH) - 1 - x
        steps = skin_steps(video, (x, y), KEEP_OUT_PX, workers)
    position = picture_position(steps, report)
    clean = remove_camera_motion(trace, table, frame_column, position, mirrored)
    # A flash of light or a blur can hide the skin, and then nobody knows what the camera did
    # between two frames. Both are lost: a gap of two is never filled, so no movement crosses it.
    unknown = np.flatnonzero(~steps["measured"])
    unknown = unknown[unknown > 0]
    lost = clean["eye_frame"].isin(np.r_[unknown - 1, unknown])
    clean.loc[lost, ["center_x", "center_y", "k_phi", "k_theta"]] = np.nan
    side = -1.0 if mirrored else 1.0
    steps = steps.assign(x=side * position[:, 0], y=position[:, 1])
    steps.attrs["mirrored"] = mirrored
    return clean, steps
