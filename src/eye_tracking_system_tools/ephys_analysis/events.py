"""Behavioural events on the block ms axis: saccades, bug trials, screen strikes.

Saccades come from the preprocessing GUI's table (``analysis/saccades/saccade_events.csv``):
one row per eye per saccade, ``saccade_on_ms`` / ``saccade_off_ms`` on the ms axis,
``concurrency`` concurrent | monocular, ``Main`` = the pair id of a concurrent saccade,
``magnitude_raw_angular`` [deg], ``bad_detections``.

Arena events come from PreyTouch's own logs (``arena_videos/trials_data.csv``,
``screen_touches.csv``), whose wall-clock times are mapped to the nearest arena frame through the
camera's ``frames_timestamps/<camera>_*.csv`` (same PC clock), then to the ms axis through the
arena frames in ``final_sync_df.csv``.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .blocks import AnalysisError, Block

GROUPS = ("concurrent", "mono_L", "mono_R")


# ----------------------------------------------------------------------------- saccades

def read_saccade_table(block: Block, drop_bad: bool = True) -> pd.DataFrame:
    p = block.saccade_csv
    if not p.exists():
        raise AnalysisError(f"{block.name}: no saccade table ({p})")
    s = pd.read_csv(p)
    if drop_bad and "bad_detections" in s:
        s = s[~s["bad_detections"].astype(bool)]
    return s


def saccade_events(block: Block, pair_onset: str = "earliest", pair_requires_both: bool = True,
                   drop_bad: bool = True) -> pd.DataFrame:
    """One row per saccade *event*: columns on_ms, off_ms, size, group, eye_rows, block.

    A concurrent pair (same ``Main``) is one event in group ``concurrent``; monocular saccades are
    ``mono_L`` / ``mono_R``.

    pair_onset:
        ``earliest``: onset = the earlier eye, offset = the later, size = mean of both eyes.
        ``L`` or ``R``: that eye's own row (onset, offset, size).
    pair_requires_both:
        keep a pair only if both of its rows survived (``drop_bad`` may remove one).
    """
    s = read_saccade_table(block, drop_bad)
    c = s[s["concurrency"] == "concurrent"]
    n = c.groupby("Main")["eye"].transform("size")
    if pair_requires_both:
        c = c[n == 2]
    if pair_onset == "earliest":
        c = c.groupby("Main").agg(on_ms=("saccade_on_ms", "min"), off_ms=("saccade_off_ms", "max"),
                                  size=("magnitude_raw_angular", "mean"))
    elif pair_onset in ("L", "R"):
        c = c[c["eye"] == pair_onset]
        c = pd.DataFrame({"on_ms": c["saccade_on_ms"].to_numpy(), "off_ms": c["saccade_off_ms"].to_numpy(),
                          "size": c["magnitude_raw_angular"].to_numpy()})
    else:
        raise AnalysisError(f"pair_onset must be earliest, L or R (got {pair_onset!r})")
    c = c.assign(group="concurrent")
    m = s[s["concurrency"] == "monocular"]
    m = pd.DataFrame({"on_ms": m["saccade_on_ms"].to_numpy(), "off_ms": m["saccade_off_ms"].to_numpy(),
                      "size": m["magnitude_raw_angular"].to_numpy(), "group": ("mono_" + m["eye"]).to_numpy()})
    out = pd.concat([c[["on_ms", "off_ms", "size", "group"]], m], ignore_index=True)
    return out.sort_values("on_ms").reset_index(drop=True).assign(block=block.block)


def exclude_near(ev: pd.DataFrame, times_ms: np.ndarray, within_ms: float,
                 col: str = "on_ms") -> pd.DataFrame:
    """Drop events whose ``col`` is within ``within_ms`` of any time in ``times_ms`` (inclusive)."""
    times_ms = np.asarray(times_ms, float)
    if not times_ms.size or not len(ev):
        return ev
    near = np.min(np.abs(ev[col].to_numpy()[:, None] - times_ms[None, :]), axis=1)
    return ev[near > within_ms]


def mark_large(ev: pd.DataFrame, top_frac: float, by=("group",)) -> pd.DataFrame:
    """Add ``large`` = size in the top ``top_frac`` within each ``by`` group (>= the quantile).

    Call per block (or include ``block`` in ``by``). ``by=()`` ranks all events of the frame together.
    """
    if by:
        thr = ev.groupby(list(by))["size"].transform(lambda v: v.quantile(1 - top_frac))
    else:
        thr = np.nanpercentile(ev["size"], 100 * (1 - top_frac))
    return ev.assign(large=ev["size"] >= thr)


# ----------------------------------------------------------------------------- arena

def _sync_arena(block: Block) -> pd.DataFrame:
    df = pd.read_csv(block.sync_csv, usecols=["Arena_frame", "ms_axis"])
    df = df[(df["Arena_frame"] >= 0) & np.isfinite(df["ms_axis"])]
    return df.sort_values("Arena_frame")


def arena_frame_times(block: Block, camera: str = "top") -> np.ndarray:
    """Unix seconds per arena frame of one camera."""
    f = sorted((block.arena / "videos" / "frames_timestamps").glob(f"{camera}_*.csv"))
    if not f:
        raise AnalysisError(f"{block.name}: no {camera}_*.csv frame timestamps")
    return pd.read_csv(f[0], index_col=0).iloc[:, 0].to_numpy(dtype=float)


def _wall_to_ms(wall: pd.Series, frame_ts: np.ndarray, sync: pd.DataFrame) -> np.ndarray:
    unix = pd.to_datetime(wall, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9
    frames = np.clip(np.searchsorted(frame_ts, unix), 0, len(frame_ts) - 1)
    return np.interp(frames, sync["Arena_frame"].to_numpy(float), sync["ms_axis"].to_numpy(float),
                     left=np.nan, right=np.nan)


def arena_events(block: Block, camera: str = "top") -> pd.DataFrame:
    """Bug trials (trial_start, trial_end) and strikes (strike_hit, strike_miss), on the ms axis.

    Columns: kind, trial, strike (strikes only, 1-based in file order), ms, wall, label.
    Empty when the block has no arena logs.
    """
    if not (block.arena / "trials_data.csv").exists() and not (block.arena / "screen_touches.csv").exists():
        return pd.DataFrame(columns=["kind", "trial", "strike", "ms", "wall", "label"])
    sync = _sync_arena(block)
    frame_ts = arena_frame_times(block, camera)
    rows = []
    tcsv = block.arena / "trials_data.csv"
    if tcsv.exists():
        tr = pd.read_csv(tcsv).reset_index(drop=True)
        tr["n"] = np.arange(1, len(tr) + 1)
        for col, kind in (("start_time", "trial_start"), ("end_time", "trial_end")):
            ms = _wall_to_ms(tr[col], frame_ts, sync)
            for (_, r), m in zip(tr.iterrows(), ms):
                rows.append(dict(kind=kind, trial=int(r["n"]), ms=m, wall=r[col],
                                 label=f"trial {r['n']}: {r.get('trial_bugs', '')}"))
    scsv = block.arena / "screen_touches.csv"
    if scsv.exists():
        st = pd.read_csv(scsv).reset_index(drop=True)
        ms = _wall_to_ms(st["time"], frame_ts, sync)
        for i, ((_, r), m) in enumerate(zip(st.iterrows(), ms), start=1):
            hit = bool(r["is_hit"])
            rows.append(dict(kind="strike_hit" if hit else "strike_miss", strike=i,
                             trial=int(r["in_block_trial_id"]), ms=m, wall=r["time"],
                             label=f"strike {i} ({'hit' if hit else 'miss'}, {r.get('bug_type', '')})"))
    ev = pd.DataFrame(rows)
    return ev.sort_values("ms").reset_index(drop=True) if len(ev) else ev


def strikes_ms(block: Block, camera: str = "top", hits_only: bool = False) -> np.ndarray:
    ev = arena_events(block, camera)
    if not len(ev):
        return np.empty(0)
    kinds = ("strike_hit",) if hits_only else ("strike_hit", "strike_miss")
    ev = ev[np.isfinite(ev["ms"].astype(float)) & ev["kind"].isin(kinds)]
    return ev["ms"].to_numpy(float)


def first_large_saccade_per_trial(block: Block, sacc: pd.DataFrame, top_frac: float,
                                  camera: str = "top") -> pd.DataFrame:
    """Per bug trial, the first saccade event in the block's top ``top_frac`` by size (all groups
    ranked together) with onset in [trial start, trial end). Trials without one are left out.

    Columns: block, trial, bug_ms, end_ms, sacc_ms, size, group, hit_ms (first hit of the trial).
    """
    big = sacc[sacc["size"] >= np.nanpercentile(sacc["size"], 100 * (1 - top_frac))]
    ev = arena_events(block, camera)
    if not len(ev):
        return pd.DataFrame()
    st = ev[ev["kind"] == "trial_start"].sort_values("trial")
    en = ev[ev["kind"] == "trial_end"].set_index("trial")["ms"]
    hit = ev[ev["kind"] == "strike_hit"].groupby("trial")["ms"].min()
    rows = []
    for _, t in st.iterrows():
        a, e = t["ms"], en.get(t["trial"], np.nan)
        x = big[(big["on_ms"] >= a) & (big["on_ms"] < e)]
        if len(x):
            r = x.iloc[0]
            rows.append(dict(block=block.block, trial=int(t["trial"]), bug_ms=a, end_ms=e,
                             sacc_ms=r["on_ms"], size=r["size"], group=r["group"],
                             hit_ms=hit.get(t["trial"], np.nan)))
    return pd.DataFrame(rows)
