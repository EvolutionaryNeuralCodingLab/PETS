"""Head angular speed from the head IMU, on the block time axis.

The PV_210 head IMU writes one row per arena TTL, so row k = arena frame k. Its own unix clock is
20-30 s off the arena PC and is never used. A file shorter than the arena video (PV_210 block 019
covers about half) only covers the frames it has rows for.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .blocks import AnalysisError, Block


def imu_file(block: Block) -> Path | None:
    """The block's ``imu/Recording_*.csv``: the one named after the top camera's start time if it
    exists, else the only one; None when there is none."""
    files = sorted((block.path / "imu").glob("Recording_*.csv"))
    if not files:
        return None
    ar = sorted((block.arena / "videos" / "frames_timestamps").glob("top_*.csv"))
    if len(ar) == 1:
        s = ar[0].stem[4:]   # top_YYYYMMDDTHHMMSS
        named = block.path / "imu" / f"Recording_{s[2:4]}_{s[4:6]}_{s[6:8]}_{s[9:11]}_{s[11:13]}_{s[13:15]}.csv"
        if named.exists():
            return named
    if len(files) == 1:
        return files[0]
    raise AnalysisError(f"{block.name}: {len(files)} IMU files and none named after the top camera")


def gyro_norm(path: Path) -> np.ndarray:
    """|gyro| [deg/s] per row of an IMU csv (``Gyro Vec`` = "(x, y, z)")."""
    g = pd.read_csv(path, usecols=["Gyro Vec"])["Gyro Vec"].str.strip("()").str.split(",", expand=True)
    return np.sqrt((g.astype(float).to_numpy() ** 2).sum(1))


def n_arena_frames(block: Block) -> int:
    ar = sorted((block.arena / "videos" / "frames_timestamps").glob("top_*.csv"))
    if len(ar) != 1:
        raise AnalysisError(f"{block.name}: expected one top_*.csv")
    with open(ar[0]) as f:
        return sum(1 for _ in f) - 1


def head_speed(block: Block, clock: str = "ms_axis", require_full: bool = False,
               max_row_mismatch: int = 1):
    """(t, |gyro|) for the IMU rows whose arena frame is in ``final_sync_df``; None without IMU.

    clock:
        ``ms_axis``: t = the block ms of the frame's first sync row.
        ``arena_ttl``: t = that row's ``Arena_TTL`` (Open Ephys sample).
    require_full:
        return None when the IMU row count differs from the arena frame count by more than
        ``max_row_mismatch`` (the file doesn't cover the block).
    """
    f = imu_file(block)
    if f is None:
        return None
    g = gyro_norm(f)
    if require_full and abs(len(g) - n_arena_frames(block)) > max_row_mismatch:
        return None
    col = {"ms_axis": "ms_axis", "arena_ttl": "Arena_TTL"}[clock]
    s = pd.read_csv(block.sync_csv, usecols=["Arena_frame", col]).dropna()
    s = s[s["Arena_frame"] >= 0].groupby("Arena_frame")[col].first()
    n = min(len(g), n_arena_frames(block)) if require_full else len(g)
    frames = np.arange(n)
    ok = np.isin(frames, s.index.to_numpy())
    return s.loc[frames[ok]].to_numpy(float), g[:n][ok]


def head_speed_per_ms(t_ms: np.ndarray, g: np.ndarray, n: int, frame_ms: int = 17) -> np.ndarray:
    """Head speed on a 1 ms grid of length n (nan where the IMU has no row): each row holds until
    the next row, the last for ``frame_ms``."""
    out = np.full(n, np.nan, np.float32)
    k = np.clip(np.round(t_ms).astype(int), 0, n - 1)
    edges = np.r_[k, min(n, k[-1] + frame_ms)]
    for i in range(len(k)):
        out[edges[i]:edges[i + 1]] = g[i]
    return out
