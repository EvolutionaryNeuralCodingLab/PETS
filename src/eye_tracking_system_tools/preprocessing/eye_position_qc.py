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


def read_keypoints(csv_path) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Every DLC body part: names, x, y, likelihood (frames x parts); row i = video frame i."""
    d = pd.read_csv(csv_path, header=[1, 2], index_col=0, low_memory=False)
    names = list(dict.fromkeys(d.columns.get_level_values(0)))
    get = lambda k: d.loc[:, [(n, k) for n in names]].to_numpy(float)  # noqa: E731
    return names, get("x"), get("y"), get("likelihood")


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


# ----------------------------------------------------------------------------- proposed correction
PARAM_COLS = ("center_x", "center_y", "width", "height", "phi")
DECISIONS = ("pending", "original", "corrected", "remove")


def per_frame_params(eye_df: pd.DataFrame, frame_col: str, cols=PARAM_COLS) -> pd.DataFrame:
    """Ellipse parameters per video frame (first row per frame), indexed by frame, gaps as NaN."""
    g = eye_df[[frame_col, *cols]].dropna(subset=[frame_col])
    g = g.assign(**{frame_col: g[frame_col].astype(int)}).groupby(frame_col).first()
    if g.empty:
        return g
    return g.reindex(pd.RangeIndex(int(g.index.min()), int(g.index.max()) + 1, name="eye_frame"))


def _lerp(a: float, b: float, t: np.ndarray) -> np.ndarray:
    return a + (b - a) * t


def _lerp_phi(a: float, b: float, t: np.ndarray) -> np.ndarray:
    """phi lives in [0, pi): take the short way round, then wrap back."""
    if not (np.isfinite(a) and np.isfinite(b)):
        return np.full(len(t), a if np.isfinite(a) else b)
    d = (b - a + np.pi / 2) % np.pi - np.pi / 2
    return (a + d * t) % np.pi


def bridge_segments(events: pd.DataFrame, params: pd.DataFrame, pad: int = 10) -> pd.DataFrame:
    """The proposed correction for every flagged event, with context for review.

    Each flagged event spans frames ``start..end``; its base is ``start-1`` and its return frame
    ``end+1`` (both valid by construction). Every ellipse parameter is bridged on a straight line
    between those two frames: nothing comes from the flagged frames themselves. Rows cover
    ``start-pad .. end+pad`` so a viewer can draw the original ellipse around the segment;
    ``corr_*`` is filled only inside it.
    """
    fl = events[events["action"] == "flagged"].reset_index(drop=True)
    out = []
    for seg_id, ev in fl.iterrows():
        s, e = int(ev.start_frame), int(ev.end_frame)
        b, r = s - 1, e + 1
        if b not in params.index or r not in params.index:
            continue
        pb, pr = params.loc[b], params.loc[r]
        frames = np.arange(max(int(params.index.min()), s - pad), min(int(params.index.max()), e + pad) + 1)
        sub = params.reindex(frames)
        inside = (frames >= s) & (frames <= e)
        t = (frames - b) / (r - b)
        corr = {c: np.where(inside, _lerp(pb[c], pr[c], t), np.nan) for c in PARAM_COLS if c != "phi"}
        corr["phi"] = np.where(inside, _lerp_phi(pb["phi"], pr["phi"], t), np.nan)
        df = pd.DataFrame({"segment_id": seg_id, "eye_frame": frames, "in_segment": inside})
        for c in PARAM_COLS:
            df[f"orig_{c}"] = sub[c].to_numpy(float)
        for c in PARAM_COLS:
            df[f"corr_{c}"] = corr[c]
        out.append(df)
    cols = ["segment_id", "eye_frame", "in_segment", *[f"orig_{c}" for c in PARAM_COLS],
            *[f"corr_{c}" for c in PARAM_COLS]]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)


def segment_table(events: pd.DataFrame) -> pd.DataFrame:
    """Flagged events numbered as review segments (same ids as ``bridge_segments``)."""
    fl = events[events["action"] == "flagged"].reset_index(drop=True)
    fl.insert(0, "segment_id", fl.index)
    return fl


def read_decisions(path: Path, segments: pd.DataFrame) -> pd.DataFrame:
    """Decisions per segment (``pending`` where none was saved), keyed by start/end frame."""
    d = segments[["segment_id", "start_frame", "end_frame"]].copy()
    d["decision"] = "pending"
    d["note"] = ""
    p = Path(path)
    if p.exists():
        old = pd.read_csv(p, keep_default_na=False)
        old = old.set_index(["start_frame", "end_frame"])
        for i, row in d.iterrows():
            key = (row.start_frame, row.end_frame)
            if key in old.index:
                d.at[i, "decision"] = str(old.loc[key, "decision"])
                d.at[i, "note"] = str(old.loc[key, "note"]) if "note" in old.columns else ""
    bad = set(d["decision"]) - set(DECISIONS)
    if bad:
        raise ValueError(f"unknown decisions in {p}: {sorted(bad)}")
    return d


def write_decisions(path: Path, decisions: pd.DataFrame) -> Path:
    bad = set(decisions["decision"]) - set(DECISIONS)
    if bad:
        raise ValueError(f"unknown decisions: {sorted(bad)}")
    decisions[["segment_id", "start_frame", "end_frame", "decision", "note"]].to_csv(path, index=False)
    return Path(path)


def apply_decisions(eye_df: pd.DataFrame, frame_col: str, corrections: pd.DataFrame,
                    decisions: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply reviewed decisions to an le_df/re_df-like table (after jitter correction).

    ``corrected``: the raw ellipse parameters take the bridged values, and ``*_corrected`` centres
    keep the frame's own jitter offset. ``remove``: geometry set to NaN. ``original``/``pending``:
    untouched. Returns the new table and counts per decision.
    """
    df = eye_df.copy()
    c = corrections[corrections["in_segment"].astype(bool)].merge(
        decisions[["segment_id", "decision"]], on="segment_id", how="left")
    counts = {k: 0 for k in DECISIONS}
    for dec, g in c.groupby("decision"):
        counts[str(dec)] = int(g["segment_id"].nunique())
    use = c[c["decision"] == "corrected"].set_index("eye_frame")
    rem = c.loc[c["decision"] == "remove", "eye_frame"].astype(int).tolist()
    if len(use):
        m = df[frame_col].isin(use.index)
        f = df.loc[m, frame_col].astype(int)
        for col in ("center_x", "center_y"):
            if f"{col}_corrected" in df.columns:
                offset = df.loc[m, f"{col}_corrected"] - df.loc[m, col]
                df.loc[m, f"{col}_corrected"] = use.loc[f, f"corr_{col}"].to_numpy() + offset.to_numpy()
        for col in PARAM_COLS:
            if col in df.columns:
                df.loc[m, col] = use.loc[f, f"corr_{col}"].to_numpy()
        if "ellipse_size" in df.columns:
            df.loc[m, "ellipse_size"] = np.pi * df.loc[m, "width"] * df.loc[m, "height"]
    if rem:
        m = df[frame_col].isin(rem)
        geo = [k for k in ("center_x", "center_y", "center_x_corrected", "center_y_corrected", "phi",
                           "ellipse_size", "width", "height") if k in df.columns]
        df.loc[m, geo] = np.nan
    counts["frames_corrected"] = int(len(use))
    counts["frames_removed"] = int(len(rem))
    return df, counts
