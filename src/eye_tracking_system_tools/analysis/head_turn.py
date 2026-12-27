"""How the head turns during eye movements, and which way the eye would go to make up for it.

The head sensor and the eye cameras are not calibrated to each other, so the head's turn (three
axes) cannot be turned into a direction of the eye by geometry. The link is learned instead, for
each eye, from moments when the eye moves slowly while the head turns: that is the eye making up
for the head. Fast movements are never used to learn it. A movement is always judged with a link
learned from *other* parts of the recording (``FOLDS`` stretches of time, each left out in turn).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from eye_tracking_system_tools.ephys_analysis.blocks import Block
from eye_tracking_system_tools.ephys_analysis.imu import imu_file

FOLDS = 5
WINDOW_MS = 100.0  # the link is learned on windows of this length
QUIET_MS = 150.0  # with nothing fast or missing this long before them
LEAST_TURN_DEG = 0.3  # in which the head turned at least this much
FEWEST_WINDOWS = 40  # else there is no link, and no direction is claimed


@dataclass
class Head:
    """Head rotation about the sensor's own three axes, added up over time (deg)."""

    ms: np.ndarray
    turned: np.ndarray  # one row per ms, three columns

    def between(self, t0, t1) -> np.ndarray:
        """Rotation from ``t0`` to ``t1``, (n, 3); nan where the sensor has no data."""
        t0, t1 = np.atleast_1d(t0).astype(float), np.atleast_1d(t1).astype(float)

        def at(t):
            return np.stack([np.interp(t, self.ms, a, np.nan, np.nan) for a in self.turned.T], 1)

        out = at(t1) - at(t0)
        # nothing is claimed across a hole in the sensor's data
        gap = np.flatnonzero(np.diff(self.ms) > 100.0)
        for a, b in zip(self.ms[gap], self.ms[gap + 1]):
            out[(t0 < b) & (t1 > a)] = np.nan
        return out


def load_head(block_path: Path | str) -> Head | None:
    """The block's head rotation on its ``ms_axis``, or None when it has no head sensor file."""
    p = Path(block_path)
    block = Block(p.parents[2], p.parents[1].name, p.parent.name, p.name.removeprefix("block_"))
    path = imu_file(block)
    if path is None:
        return None
    text = pd.read_csv(path, usecols=["Gyro Vec"])["Gyro Vec"]
    speed = text.str.strip("()").str.split(",", expand=True).astype(float).to_numpy()
    # row k of the file is arena frame k (see ephys_analysis/imu.py)
    sync = pd.read_csv(block.sync_csv, usecols=["Arena_frame", "ms_axis"]).dropna()
    first = sync[sync.Arena_frame >= 0].groupby("Arena_frame").ms_axis.first()
    frames = np.arange(len(speed))
    ok = np.isin(frames, first.index.to_numpy())
    ms, speed = first.loc[frames[ok]].to_numpy(float), speed[ok]
    still = np.linalg.norm(speed, axis=1) < 5.0
    if still.any():
        speed = speed - np.median(speed[still], axis=0)  # the sensor's reading at rest
    step = (speed[1:] + speed[:-1]) / 2 * np.diff(ms)[:, None] / 1000.0
    return Head(ms, np.vstack([np.zeros(3), np.cumsum(step, axis=0)]))


class Link:
    """What the eye does to make up for a head turn, learned from slow eye movement."""

    def __init__(self, trace: pd.DataFrame, movements: pd.DataFrame, head: Head):
        ms = trace["ms_axis"].to_numpy(float)
        pos = trace[["k_phi", "k_theta"]].to_numpy(float)
        busy = np.isnan(pos).any(axis=1)
        fast = movements[movements["crosses_threshold"]]
        for a, b in zip(fast["before_row"], fast["end_row"]):
            busy[a : b + 1] = True
        row_ms = float(np.median(np.diff(ms)))
        w, q = int(round(WINDOW_MS / row_ms)), int(round(QUIET_MS / row_ms))
        count = np.r_[0, np.cumsum(busy)]
        start = np.arange(q, len(ms) - w, w)
        start = start[count[start + w + 1] - count[start - q] == 0]
        turn, eye = head.between(ms[start], ms[start + w]), pos[start + w] - pos[start]
        use = np.linalg.norm(turn, axis=1) > LEAST_TURN_DEG
        self.turn, self.eye, at = turn[use], eye[use], ms[start][use]
        self.edges = np.linspace(ms[0], ms[-1], FOLDS + 1)[1:-1]
        self.fold = np.digitize(at, self.edges)
        self.n = len(at)
        self.head = head
        self.maps = [self._fit(self.fold != k) for k in range(FOLDS)]

    def _fit(self, use) -> np.ndarray | None:
        if use.sum() < FEWEST_WINDOWS:
            return None
        return np.linalg.lstsq(self.turn[use], self.eye[use], rcond=None)[0]

    def explained(self) -> float:
        """Share of the slow eye movement the link predicts, on windows it was not learned from."""
        if any(m is None for m in self.maps):
            return float("nan")
        guess = np.stack([t @ self.maps[k] for t, k in zip(self.turn, self.fold)])
        return float(1 - ((self.eye - guess) ** 2).sum() / (self.eye**2).sum())

    def compensation(self, t0, t1) -> tuple[np.ndarray, np.ndarray]:
        """The head's turn (deg) and the eye movement that would make up for it, (n,), (n, 2)."""
        t0, t1 = np.atleast_1d(t0).astype(float), np.atleast_1d(t1).astype(float)
        turn = self.head.between(t0, t1)
        guess = np.full((len(turn), 2), np.nan)
        for k, which in enumerate(np.digitize((t0 + t1) / 2, self.edges)):
            if self.maps[which] is not None:
                guess[k] = turn[k] @ self.maps[which]
        return np.linalg.norm(turn, axis=1), guess
