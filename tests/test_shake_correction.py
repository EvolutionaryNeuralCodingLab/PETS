"""The camera-shake correction moves the pupil back by exactly what the picture moved."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import pytest

from eye_tracking_system_tools.preprocessing.block_sync_core import (
    compute_cross_correlation_standalone,
)
from eye_tracking_system_tools.preprocessing.BlockSync_class import BlockSync

ROI = (60, 60, 90, 70)
PUPIL = (100.0, 80.0)
# Different sideways and up-down, so that exchanged axes cannot pass.
MOVES = {"le": (7, -3), "re": (-4, 9)}  # (right, down) in px, from frame 30 on
N = 60


def _video(path, move):
    rng = np.random.default_rng(0)
    picture = cv2.GaussianBlur((rng.random((200, 240)) * 255).astype(np.uint8), (0, 0), 2)
    picture = cv2.normalize(picture, None, 0, 255, cv2.NORM_MINMAX)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (240, 200))
    for i in range(N):
        x, y = move if i >= 30 else (0, 0)
        shift = np.float32([[1, 0, x], [0, 1, y]])
        moved = cv2.warpAffine(picture, shift, (240, 200))
        writer.write(cv2.cvtColor(moved, cv2.COLOR_GRAY2BGR))
    writer.release()


def _eye_table(frame_column, move):
    """What tracking sees: a still pupil that moves only with the picture."""
    moved = np.arange(N) >= 30
    return pd.DataFrame(
        {
            "Arena_TTL": np.arange(N) * 330.0,
            frame_column: np.arange(N, dtype=float),
            "center_x": PUPIL[0] + move[0] * moved,
            "center_y": PUPIL[1] + move[1] * moved,
        }
    )


@pytest.mark.parametrize("report", ["block", "batch"])
def test_a_moving_picture_is_fully_corrected(tmp_path, report):
    block = BlockSync.__new__(BlockSync)
    for eye, column in (("le", "L_eye_frame"), ("re", "R_eye_frame")):
        video = tmp_path / f"{eye}.avi"
        _video(video, MOVES[eye])
        if report == "block":
            shake = block.compute_cross_correlation(str(video), ROI)
        else:
            shake = compute_cross_correlation_standalone(video, ROI, show_progress=False)
        setattr(block, f"{eye}_jitter_dict", shake)
        setattr(block, f"{eye}_df", _eye_table(column, MOVES[eye]))

    block.correct_jitter()

    # The report starts one frame late, so leave out the frames around the move.
    settled = np.r_[0:28, 32 : N - 2]
    for eye in ("le", "re"):
        table = getattr(block, f"{eye}_df").iloc[settled]
        np.testing.assert_allclose(table["center_x_corrected"], PUPIL[0], atol=1)
        np.testing.assert_allclose(table["center_y_corrected"], PUPIL[1], atol=1)
