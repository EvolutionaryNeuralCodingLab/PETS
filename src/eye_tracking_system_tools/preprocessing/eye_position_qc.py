"""Eye position quality control: spike-and-return frames in a pupil-centre trace.

An eye does not jump several pixels and come back within a few frames: a saccade leaves and stays,
with its own acceleration and deceleration. A centre that leaves its position and returns within
``max_frames`` (100 ms at 60 Hz) points at a bad annotation or fit, whatever its cause: an ellipse
resting on half a ring of keypoints, a corneal glint on the pupil edge, haze, the eyelid, a
reflection. (First seen on the PV_210 left eye, 2026-12-09, where the glint sat on the caudal edge.)

The rule, per eye and block (every number is reported):

1. ``jump``: frame-to-frame centre displacement on consecutive valid frames ``d``.
   ``J = max(jump_floor_px, median(d) + jump_k * 1.4826 * MAD(d))``: the block's own fixation
   jitter sets the bar, never below the floor.
2. ``return``: an excursion starts with a jump > J from frame ``i-1`` (the base) and ends at the
   first valid frame within ``R = max(return_floor_px, return_frac * J)`` of the base, at most
   ``max_frames`` later. Without a return it is a step (a real movement) and is left alone.
3. ``evidence``: the shape is never enough on its own. At least one excursion frame must also have
   weak keypoints: fewer than ``evidence_min_points`` pupil points above the eye's DLC cutoff, or a
   largest angular gap between them (around the fitted centre) above ``evidence_max_gap_deg``
   (a half ring). Such excursions are ``flagged``; the rest are ``kept_no_evidence``.
4. Frames listed in ``skip_frames`` (e.g. LED-blink epochs, already catalogued) are not acted on.

This module only finds and reports. Whether flagged frames are catalogued (noise-epoch category
``position_qc``) or also set to NaN is the caller's choice; report-only is the default. No value is
ever invented here.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class PositionQcParams:
    jump_floor_px: float = 2.0
    jump_k: float = 10.0
    return_floor_px: float = 1.0
    return_frac: float = 0.5
    max_frames: int = 6
    evidence_min_points: int = 9
    evidence_max_gap_deg: float = 120.0

    @classmethod
    def from_dict(cls, d: dict | None) -> "PositionQcParams":
        d = dict(d or {})
        unknown = set(d) - set(cls.__dataclass_fields__)
        if unknown:
            raise KeyError(f"unknown position QC parameters: {sorted(unknown)}")
        return cls(**d)

    def to_dict(self) -> dict:
        return asdict(self)


EVENT_COLUMNS = ["start_frame", "end_frame", "n_frames", "jump_px", "peak_px", "return_residual_px",
                 "min_points", "max_gap_deg", "reasons", "action"]


def read_pupil_likelihoods(csv_path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x, y, likelihood (frames x pupil points) from a DLC csv; row i = video frame i."""
    d = pd.read_csv(csv_path, header=[1, 2], index_col=0, low_memory=False)
    names = [c for c in dict.fromkeys(d.columns.get_level_values(0)) if str(c).startswith("Pupil")]
    get = lambda k: d.loc[:, [(n, k) for n in names]].to_numpy(float)  # noqa: E731
    return get("x"), get("y"), get("likelihood")


def keypoint_evidence(X: np.ndarray, Y: np.ndarray, L: np.ndarray, cutoff: float,
                      center_x: np.ndarray, center_y: np.ndarray) -> pd.DataFrame:
    """Per video frame: pupil points above ``cutoff`` and their largest angular gap (degrees)
    around the given ellipse centre (raw video coordinates, same frame numbering)."""
    n = min(len(L), len(center_x))
    used = np.isfinite(X[:n]) & np.isfinite(Y[:n]) & (np.nan_to_num(L[:n], nan=-1) > cutoff)
    ang = np.arctan2(Y[:n] - center_y[:n, None], X[:n] - center_x[:n, None])
    ang = np.where(used, ang, np.nan)
    srt = np.sort(ang, axis=1)  # NaN last
    k = used.sum(1)
    gap = np.full(n, np.nan)
    for i in np.where((k >= 2) & np.isfinite(center_x[:n]) & np.isfinite(center_y[:n]))[0]:
        a = srt[i, :k[i]]
        gap[i] = np.degrees(np.max(np.diff(np.r_[a, a[0] + 2 * np.pi])))
    return pd.DataFrame({"n_points": k, "max_gap_deg": gap}, index=pd.RangeIndex(n, name="eye_frame"))


def jump_thresholds(x: np.ndarray, y: np.ndarray, p: PositionQcParams) -> dict:
    d = np.hypot(np.diff(x), np.diff(y))
    d = d[np.isfinite(d)]
    if d.size == 0:
        med = mad = np.nan
        J = p.jump_floor_px
    else:
        med = float(np.median(d))
        mad = float(np.median(np.abs(d - med)))
        J = max(p.jump_floor_px, med + p.jump_k * 1.4826 * mad)
    R = max(p.return_floor_px, p.return_frac * J)
    return {"jump_px": float(J), "return_px": float(R), "step_median_px": med, "step_mad_px": mad,
            "n_steps": int(d.size)}


def find_spike_events(frames: np.ndarray, x: np.ndarray, y: np.ndarray, evidence: pd.DataFrame,
                      params: PositionQcParams | None = None, skip_frames=()) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Find spike-and-return excursions in one eye's centre trace (report only).

    ``frames`` are consecutive video frame numbers (gaps as NaN in x/y), ``evidence`` is indexed by
    video frame (``keypoint_evidence``). Returns ``(events, flagged_frames, info)``.
    """
    p = params or PositionQcParams()
    frames = np.asarray(frames, dtype=int)
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if len(frames) > 1 and not np.all(np.diff(frames) == 1):
        raise ValueError("frames must be consecutive; reindex and leave missing frames as NaN")
    th = jump_thresholds(x, y, p)
    J, R = th["jump_px"], th["return_px"]
    ok = np.isfinite(x) & np.isfinite(y)
    skip = set(int(f) for f in skip_frames)
    ev = evidence.reindex(frames)
    npts = ev["n_points"].to_numpy(float)
    gaps = ev["max_gap_deg"].to_numpy(float)

    rows, flagged, n_steps = [], [], 0
    i, n = 1, len(frames)
    while i < n:
        if not (ok[i - 1] and ok[i]):
            i += 1
            continue
        jump = float(np.hypot(x[i] - x[i - 1], y[i] - y[i - 1]))
        if jump <= J:
            i += 1
            continue
        bx, by = x[i - 1], y[i - 1]
        ret = None
        for j in range(i + 1, min(i + p.max_frames, n - 1) + 1):
            if ok[j] and np.hypot(x[j] - bx, y[j] - by) <= R:
                ret = j
                break
        if ret is None:
            n_steps += 1
            i += 1
            continue
        seg = slice(i, ret)
        dist = np.hypot(x[seg] - bx, y[seg] - by)
        reasons = []
        seg_pts, seg_gap = npts[seg], gaps[seg]
        if np.any(seg_pts < p.evidence_min_points):
            reasons.append("few_points")
        if np.any(seg_gap > p.evidence_max_gap_deg):
            reasons.append("half_ring")
        seg_frames = frames[seg]
        if skip.intersection(seg_frames.tolist()):
            action = "skipped_catalogued"
        elif reasons:
            action = "flagged"
            flagged.extend(seg_frames.tolist())
        else:
            action = "kept_no_evidence"
        rows.append({
            "start_frame": int(seg_frames[0]), "end_frame": int(seg_frames[-1]),
            "n_frames": int(ret - i), "jump_px": jump,
            "peak_px": float(np.nanmax(dist)) if np.isfinite(dist).any() else np.nan,
            "return_residual_px": float(np.hypot(x[ret] - bx, y[ret] - by)),
            "min_points": float(np.nanmin(seg_pts)) if np.isfinite(seg_pts).any() else np.nan,
            "max_gap_deg": float(np.nanmax(seg_gap)) if np.isfinite(seg_gap).any() else np.nan,
            "reasons": "+".join(reasons), "action": action,
        })
        i = ret + 1
    events = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    info = {**th, "params": p.to_dict(), "n_events": int(len(events)),
            "n_flagged_events": int((events.action == "flagged").sum()) if len(events) else 0,
            "n_kept_no_evidence": int((events.action == "kept_no_evidence").sum()) if len(events) else 0,
            "n_skipped_catalogued": int((events.action == "skipped_catalogued").sum()) if len(events) else 0,
            "n_frames_flagged": int(len(flagged)), "n_steps_left_alone": int(n_steps)}
    return events, np.asarray(sorted(set(flagged)), dtype=int), info


def per_frame_trace(eye_df: pd.DataFrame, frame_col: str, x_col: str, y_col: str) -> tuple[np.ndarray, ...]:
    """One value per video frame from an le_df/re_df (rows are Arena ticks; frames may repeat or be
    missing). Returns consecutive ``frames`` and ``x``, ``y`` with NaN where a frame has no value."""
    g = eye_df[[frame_col, x_col, y_col]].dropna(subset=[frame_col]).groupby(frame_col).first()
    if g.empty:
        return np.array([], int), np.array([]), np.array([])
    idx = np.arange(int(g.index.min()), int(g.index.max()) + 1)
    g = g.reindex(idx)
    return idx, g[x_col].to_numpy(float), g[y_col].to_numpy(float)


def write_events(path: Path, events: pd.DataFrame, info: dict) -> None:
    events.to_csv(path, index=False)
    Path(path).with_suffix(".json").write_text(pd.Series(info).to_json(indent=1))


CATEGORY_POSITION_QC = "position_qc"
