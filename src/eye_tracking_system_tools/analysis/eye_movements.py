"""Find every eye movement in one eye's trace, and say what each frame's part in it is.

This stands beside the old saccade detector (``saccade_events.py``) and shares no
code with it. It finds and measures (``find_movements``), then says which movements
cannot be trusted and why (``set_aside``). ``eye_movement_kinds.py`` names the kinds.

Two tables come out:

* **movements**, one row each: where it starts and ends, size, direction, speed, phases;
* **samples**, one row for each frame of each movement, with its role:

  ============  ==============================================================
  before        the frame the size is measured from; the eye has not moved yet
  buildup       already moving the same way, under the threshold
  fast          above the threshold
  dip           the single slow frame inside a movement that was joined over it
  deceleration  still moving the same way, back under the threshold
  slow          any frame of a movement that never crosses the threshold
  missing       the lost frame inside a movement that was bridged over it
  ============  ==============================================================

A frame's speed is that of the step that *ends* on it. So the size is the position
on the last frame minus the position on the ``before`` frame, and includes the first
step. The ``before`` frame of one movement can be the last frame of the one before it.

A lost frame has no position and no speed, and none is made up. When a single lost frame
is crossed fast, in line with the movement around it, the movement is kept whole and marked
``bridged``; the frame after the gap then carries the mean speed across it.

Speeds are in degrees per second of real video time. The eye cameras run at about
62.4 frames a second while the synced table has 60 rows a second, so about one row in
25 steps over a video frame. That step covers twice the time, and is not twice as fast.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

DEFAULT_SETTINGS = Path(__file__).resolve().parents[3] / "configs" / "eye_movements.yaml"
PHASES = ("buildup", "fast", "deceleration")
_MEDIAN_OF_RAYLEIGH = 1.1774  # median length of a 2-D step whose sides have sigma 1


@dataclass(frozen=True)
class Settings:
    """See ``configs/eye_movements.yaml``, which explains each one."""

    fast_deg_per_60hz_frame: float = 0.8
    max_buildup_frames: int = 2
    max_deceleration_frames: int | None = None  # None: as long as it keeps moving
    same_way_deg: float = 45.0
    noise_times: float = 3.0
    cut_turn_deg: float = 90.0
    join_slow_frames: int = 1
    slow_window_frames: int = 5
    slow_min_size_deg: float = 0.5
    slow_end_noise: float = 1.5
    noise_window_s: float = 10.0
    noise_min_still_frames: int = 120
    still_margin_s: float = 0.25
    bridge_in_line_deg: float = 60.0
    near_gap_frames: int = 3
    pupil_change_per_frame: float = 0.08
    undone_share: float = 0.5
    trust_limit_deg: float = 1.0
    head_turns_deg: float = 0.5
    with_or_against_deg: float = 60.0
    compensation_least_share: float = 0.25
    return_within_ms: float = 100.0

    @property
    def fast_deg_per_s(self) -> float:
        return self.fast_deg_per_60hz_frame * 60.0


def load_settings(path: Path | str = DEFAULT_SETTINGS) -> Settings:
    given = yaml.safe_load(Path(path).read_text()) or {}
    unknown = set(given) - {f.name for f in fields(Settings)}
    if unknown:
        raise ValueError(f"{path}: unknown settings {sorted(unknown)}")
    return Settings(**given)


# --- small helpers ---------------------------------------------------------


def _angle(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    return np.degrees(np.arctan2(v[..., 1], v[..., 0]))


def _turn(a, b):
    """Angle between two directions, 0 to 180 degrees."""
    return np.abs((np.asarray(a) - np.asarray(b) + 180.0) % 360.0 - 180.0)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """First and last index of each run of True."""
    edge = np.flatnonzero(np.diff(np.r_[0, np.asarray(mask, dtype=int), 0]))
    return [(int(a), int(b) - 1) for a, b in edge.reshape(-1, 2)]


def _widen(mask: np.ndarray, n: int) -> np.ndarray:
    return np.convolve(mask, np.ones(2 * n + 1), "same") > 0.5 if n else mask


def pixels_per_radian(trace: pd.DataFrame) -> float:
    """The scale the Kerr angles were made with, read back from the angles themselves.

    ``k_phi = arcsin((center_x - reference_x) / scale)``, so the slope is the scale.
    """
    x = np.sin(np.radians(trace["k_phi"].to_numpy(float)))
    y = trace["center_x"].to_numpy(float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2 or np.ptp(x[ok]) == 0:
        return float("nan")
    return float(np.polyfit(x[ok], y[ok], 1)[0])


# --- the trace, step by step -----------------------------------------------


class _Steps:
    """The trace with repeated video frames taken out, and everything measured on it."""

    def __init__(self, trace: pd.DataFrame, s: Settings):
        ms = trace["ms_axis"].to_numpy(float)
        video = (
            trace["eye_frame"].to_numpy(float)
            if "eye_frame" in trace
            else np.arange(len(trace), dtype=float)
        )
        # A video frame shown on two rows is one sample, not a frame of no movement.
        repeat = np.r_[False, np.diff(video) == 0]
        self.row = np.flatnonzero(~repeat)
        self.ms = ms[self.row]
        self.video = video[self.row]
        self.pos = trace[["k_phi", "k_theta"]].to_numpy(float)[self.row]
        self.pos[np.isnan(self.pos).any(axis=1)] = np.nan
        self.px = trace[["center_x", "center_y"]].to_numpy(float)[self.row]
        self.missing = np.isnan(self.pos[:, 0])
        self.n = len(self.row)

        d_video = np.r_[np.nan, np.diff(self.video)]
        d_ms = np.r_[np.nan, np.diff(self.ms)]
        ok = np.isfinite(d_video) & (d_video > 0)
        self.frame_ms = float(d_ms[ok].sum() / d_video[ok].sum()) if ok.any() else np.nan

        self.step = np.vstack([[np.nan, np.nan], np.diff(self.pos, axis=0)])
        self.step[~ok] = np.nan
        self.frames = np.where(ok, d_video, np.nan)
        with np.errstate(invalid="ignore"):
            length = np.hypot(*self.step.T)
            self.per_frame = length / self.frames
            self.speed = self.per_frame / (self.frame_ms / 1000.0)
            self.fast = self.speed > s.fast_deg_per_s
        self.angle = _angle(self.step)
        self.known = np.isfinite(self.speed)

        margin = int(round(s.still_margin_s * 1000.0 / self.frame_ms))
        self.still = ~_widen(~self.known | self.fast, margin)
        self.step_noise = self._local_noise(self.per_frame, self.still, s)

        w = s.slow_window_frames
        net = np.full(self.n, np.nan)
        net[w:] = np.hypot(*(self.pos[w:] - self.pos[:-w]).T)
        whole = np.zeros(self.n, dtype=bool)
        count = np.r_[0, np.cumsum(self.still)]
        whole[w:] = (count[w + 1 :] - count[1:-w]) == w
        noise = self._local_noise(net, whole, s)
        # net[i] belongs to the middle step of its window
        self.window_noise = np.r_[noise[w // 2 :], np.full(w // 2, noise[-1])]

        width = (
            trace["pupil_diameter"].to_numpy(float)[self.row]
            if "pupil_diameter" in trace
            else np.full(self.n, np.nan)
        )
        usual = np.nanmedian(width) if np.isfinite(width).any() else np.nan
        # change of the pupil's size on each step, per video frame, as a share of its usual size
        self.pupil_change = np.abs(np.r_[np.nan, np.diff(width)]) / usual / self.frames
        self.bridged = np.zeros(self.n, dtype=bool)
        self._bridge(s, width, usual)

    def _bridge(self, s: Settings, width, usual) -> None:
        """Single lost frames inside a fast movement: join the frames on both sides of them."""
        for i, j in _runs(self.missing):
            if i != j or i < 2 or i + 2 >= self.n:
                continue
            across = self.pos[i + 1] - self.pos[i - 1]
            frames = self.video[i + 1] - self.video[i - 1]
            speed = float(np.hypot(*across)) / frames / (self.frame_ms / 1000.0)
            if not speed > s.fast_deg_per_s:
                continue
            beside = [
                k
                for k in (i - 1, i + 2)
                if self.known[k] and self.per_frame[k] > s.noise_times * self.step_noise[k]
            ]
            way = _angle(across)
            if not beside or (_turn(self.angle[beside], way) > s.bridge_in_line_deg).any():
                continue
            self.bridged[i] = True
            self.known[i : i + 2] = self.fast[i : i + 2] = True
            self.angle[i : i + 2] = way
            self.step[i + 1], self.frames[i + 1], self.speed[i + 1] = across, frames, speed
            self.per_frame[i + 1] = speed * self.frame_ms / 1000.0
            self.pupil_change[i + 1] = abs(width[i + 1] - width[i - 1]) / usual / frames

    def _local_noise(self, value, use, s: Settings) -> np.ndarray:
        x = pd.Series(np.where(use, value, np.nan))
        win = int(round(s.noise_window_s * 1000.0 / self.frame_ms))
        local = x.rolling(win, center=True, min_periods=s.noise_min_still_frames).median()
        local = local.interpolate(limit_direction="both")
        if local.isna().all():  # hardly any still frames: one number for the whole trace
            whole = x if x.notna().any() else pd.Series(np.where(self.fast, np.nan, value))
            local = local.fillna(whole.median())
        return local.to_numpy() / _MEDIAN_OF_RAYLEIGH


# --- finding ---------------------------------------------------------------


def _fast_parts(t: _Steps, s: Settings) -> list[dict]:
    """Fast stretches, cut at sharp turns, joined across a single slow frame."""
    parts: list[dict] = []
    for a, b in _runs(t.fast):
        first = a
        for i in range(a, b + 1):
            cut = i < b and _turn(t.angle[i + 1], t.angle[i]) > s.cut_turn_deg
            if i == b or cut:
                parts.append(
                    dict(a=first, b=i, dips=[], cut_start=first > a, cut_end=bool(cut))
                )
                first = i + 1

    joined: list[dict] = []
    for p in parts:
        q = joined[-1] if joined else None
        between = p["a"] - q["b"] - 1 if q else -1
        if (
            q
            and 0 < between <= s.join_slow_frames
            and t.known[q["b"] + 1 : p["a"]].all()
            and _turn(_direction(t, q["a"], q["b"]), _direction(t, p["a"], p["b"]))
            <= s.same_way_deg
        ):
            q["dips"] += range(q["b"] + 1, p["a"])
            q["b"], q["cut_end"] = p["b"], p["cut_end"]
        else:
            joined.append(p)
    return joined


def _direction(t: _Steps, a: int, b: int) -> float:
    return float(_angle(t.pos[b] - t.pos[a - 1]))


def _extend(t: _Steps, s: Settings, i: int, way: int, stop: int, most: int | None, direction: float):
    """How many frames from ``i`` on still move the same way, and whether the limit cut it."""

    def moves(k):
        return (
            0 < k < t.n
            and (k - stop) * way < 0
            and t.known[k]
            and not t.fast[k]
            and _turn(t.angle[k], direction) <= s.same_way_deg
            and t.per_frame[k] > s.noise_times * t.step_noise[k]
        )

    most = t.n if most is None else most
    n = 0
    while n < most and moves(i + way * n):
        n += 1
    return n, bool(n == most and moves(i + way * n))


def _add_phases(t: _Steps, s: Settings, parts: list[dict]) -> None:
    """Buildup and deceleration. A frame between two movements goes to the earlier one."""
    for k, p in enumerate(parts):
        direction = _direction(t, p["a"], p["b"])
        before = parts[k - 1]["end"] if k else 0
        after = parts[k + 1]["a"] if k + 1 < len(parts) else t.n
        n, p["buildup_limited"] = _extend(
            t, s, p["a"] - 1, -1, before, s.max_buildup_frames, direction
        )
        p["start"] = p["a"] - n
        n, p["deceleration_limited"] = _extend(
            t, s, p["b"] + 1, 1, after, s.max_deceleration_frames, direction
        )
        p["end"] = p["b"] + n


def _slow_parts(t: _Steps, s: Settings, taken: list[dict]) -> list[dict]:
    """Movements that never cross the threshold, in what the fast ones leave free."""
    free = t.known.copy()
    for p in taken:
        free[p["start"] : p["end"] + 1] = False
    half = s.slow_window_frames // 2
    out = []
    for a, b in _runs(free):
        step = np.arange(a, b + 1)
        lo, hi = np.maximum(a - 1, step - 1 - half), np.minimum(b, step + half)
        net = t.pos[hi] - t.pos[lo]
        moving = np.hypot(*net.T) > s.noise_times * t.window_noise[step]
        way = _angle(net)
        for i, j in _runs(moving):
            first = i
            for k in range(i, j + 1):
                if k == j or _turn(way[k + 1], way[k]) > s.cut_turn_deg:
                    found = _trim(t, a + first, a + k, s.slow_end_noise)
                    if found and found["size"] >= s.slow_min_size_deg:
                        out.append(found)
                    first = k + 1
    return out


def _trim(t: _Steps, a: int, b: int, noise_times: float) -> dict | None:
    """The window blurs both ends, so find them on the frames themselves.

    Along the movement's direction: from the last frame still at the lowest point to the
    first frame at the highest, where "at" allows for the tracking noise. Without that
    allowance, noise on the still frames beside the movement pushes both ends outwards.
    """
    pos = t.pos[a - 1 : b + 1]
    net = pos[-1] - pos[0]
    along = pos @ net / max(float(np.hypot(*net)), 1e-12)
    allow = noise_times * float(np.median(t.step_noise[a : b + 1]))
    end = int(np.argmax(along))
    before = int(np.argmin(along[: end + 1]))
    if end <= before:
        return None
    middle = (along[before] + along[end]) / 2
    allow = min(allow, middle - along[before])
    low = np.flatnonzero(along[before : end + 1] <= along[before] + allow)
    before += int(low[-1])
    high = np.flatnonzero(along[before : end + 1] >= along[end] - allow)
    end = before + int(high[0])
    if end <= before:
        return None
    return dict(
        start=a + before,
        end=a - 1 + end,
        a=None,
        b=None,
        dips=[],
        cut_start=False,
        cut_end=False,
        buildup_limited=False,
        deceleration_limited=False,
        size=float(np.hypot(*(pos[end] - pos[before]))),
    )


# --- the two tables --------------------------------------------------------


def _top(x: np.ndarray) -> float:
    return float(np.nanmax(x)) if np.isfinite(x).any() else float("nan")


def _roles(t: _Steps, p: dict) -> list[str]:
    if p["a"] is None:
        return ["slow"] * (p["end"] - p["start"] + 1)
    return [
        "buildup" if i < p["a"]
        else "deceleration" if i > p["b"]
        else "dip" if i in p["dips"]
        else "missing" if t.bridged[i]
        else "fast"
        for i in range(p["start"], p["end"] + 1)
    ]


def _tables(t: _Steps, parts: list[dict], scale: float, same_way_deg: float) -> tuple[pd.DataFrame, pd.DataFrame]:
    lost = np.flatnonzero(t.missing)
    movements, samples = [], []
    last_end = None
    for number, p in enumerate(parts):
        start, end, before = p["start"], p["end"], p["start"] - 1
        frames = np.arange(start, end + 1)
        roles = np.array(_roles(t, p))
        d_deg, d_px = t.pos[end] - t.pos[before], t.px[end] - t.px[before]
        peak = start + int(np.nanargmax(t.speed[frames]))
        k = int(np.searchsorted(lost, start))
        gap_before = before - lost[k - 1] if k else np.nan
        k = int(np.searchsorted(lost, end))
        gap_after = lost[k] - end if k < len(lost) else np.nan
        # a jump of one frame: what is left of it one frame later, as a share of its size
        left = np.nan
        if p["a"] is not None and start == end and end + 1 < t.n:
            left = float(np.hypot(*(t.pos[end + 1] - t.pos[before])) / np.hypot(*d_deg))
        row = {
            "movement": number,
            "before_row": t.row[before],
            "start_row": t.row[start],
            "end_row": t.row[end],
            "before_ms": t.ms[before],
            "start_ms": t.ms[start],
            "end_ms": t.ms[end],
            "duration_ms": float((t.video[end] - t.video[before]) * t.frame_ms),
            "size_deg": float(np.hypot(*d_deg)),
            "direction_deg": float(_angle(d_deg) % 360.0),
            "d_phi_deg": d_deg[0],
            "d_theta_deg": d_deg[1],
            "size_px": float(np.hypot(*d_px)),
            "d_x_px": d_px[0],
            "d_y_px": d_px[1],
            "pixels_per_radian": scale,
            "top_speed_deg_s": t.speed[peak],
            "top_speed_ms": t.ms[peak],
            "crosses_threshold": p["a"] is not None,
            "cross_up_row": t.row[p["a"]] if p["a"] is not None else pd.NA,
            "cross_down_row": t.row[p["b"]] if p["a"] is not None else pd.NA,
            "cut_start": p["cut_start"],
            "cut_end": p["cut_end"],
            "joined_over": len(p["dips"]),
            "buildup_limited": p["buildup_limited"],
            "deceleration_limited": p["deceleration_limited"],
            "continues_last": bool(
                last_end == before
                and p["a"] is None
                and movements[-1]["crosses_threshold"]
                and _turn(_angle(d_deg), movements[-1]["direction_deg"]) <= same_way_deg
            ),
            "since_last_ms": t.ms[before] - t.ms[last_end] if last_end is not None else np.nan,
            "frames_from_gap_before": gap_before,
            "frames_from_gap_after": gap_after,
            "bridged": bool(t.bridged[frames].any()),
            "top_pupil_change": _top(t.pupil_change[frames]),
            "left_after_one_frame": left,
        }
        for phase in PHASES:
            mine = frames[(roles == phase) | (np.isin(roles, ("dip", "missing")) & (phase == "fast"))]
            row[f"{phase}_frames"] = len(mine)
            row[f"{phase}_size_deg"] = (
                float(np.hypot(*(t.pos[mine[-1]] - t.pos[mine[0] - 1]))) if len(mine) else 0.0
            )
            row[f"{phase}_top_speed_deg_s"] = _top(t.speed[mine])
        movements.append(row)

        for i, role in zip([before, *frames], ["before", *roles]):
            up = i in frames and t.fast[i] and (i == start or not t.fast[i - 1])
            down = i in frames and t.fast[i] and (i + 1 >= t.n or not t.fast[i + 1])
            if t.bridged[i]:  # it has no speed, so the crossing is marked on the frame after
                up = down = False
            elif t.bridged[i - 1] and i > start:
                up = up or i - 1 == start or not t.fast[i - 2]
            samples.append(
                {
                    "movement": number,
                    "row": t.row[i],
                    "video_frame": t.video[i],
                    "ms": t.ms[i],
                    "role": role,
                    # the step into the 'before' frame is not part of this movement
                    "speed_deg_s": t.speed[i],
                    "crosses_up": bool(up and not (i == p["a"] and p["cut_start"])),
                    "crosses_down": bool(down and not (i == p["b"] and p["cut_end"])),
                    "phi_deg": t.pos[i, 0],
                    "theta_deg": t.pos[i, 1],
                    "x_px": t.px[i, 0],
                    "y_px": t.px[i, 1],
                }
            )
        last_end = end
    m = pd.DataFrame(movements)
    if len(m):
        m[["cross_up_row", "cross_down_row"]] = m[["cross_up_row", "cross_down_row"]].astype("Int64")
    return m, pd.DataFrame(samples)


def find_movements(
    trace: pd.DataFrame, settings: Settings | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every movement in one eye's trace: ``(movements, samples)``.

    ``trace`` needs ``ms_axis``, ``k_phi``, ``k_theta``, ``center_x`` and ``center_y``,
    and ``eye_frame`` to know the real video time. Rows are counted from 0. The trace is
    not changed. Nothing is judged here, see ``set_aside``.
    """
    s = settings or Settings()
    t = _Steps(trace, s)
    parts = _fast_parts(t, s)
    _add_phases(t, s, parts)
    parts = sorted(parts + _slow_parts(t, s, parts), key=lambda p: p["start"])
    movements, samples = _tables(t, parts, pixels_per_radian(trace), s.same_way_deg)
    for table in (movements, samples):
        table.attrs.update(settings=asdict(s), video_frame_ms=t.frame_ms)
    return movements, samples


def set_aside(movements: pd.DataFrame, settings: Settings | None = None) -> pd.DataFrame:
    """Which movements cannot be trusted, and why. Works on the movement table alone, so a
    limit can change without finding the movements again.

    Adds one column for each test, and three that sum them up:

    * ``quality``: ``artifact`` (a lost frame beside it, or no real size), ``suspect``
      (tracked, but it looks wrong), ``small`` (below the trust limit) or ``good``;
    * ``reason``: every test it failed, in words, the deciding one first;
    * ``counted``: true for ``good`` only.
    """
    s = settings or Settings()
    m = movements.copy()
    if m.empty:
        return m
    m["near_gap"] = (m["frames_from_gap_before"] <= s.near_gap_frames) | (
        m["frames_from_gap_after"] <= s.near_gap_frames
    )
    m["no_real_size"] = ~(m["size_deg"] >= s.slow_min_size_deg)
    m["pupil_size_jump"] = m["top_pupil_change"] > s.pupil_change_per_frame
    m["undone"] = m["left_after_one_frame"] < s.undone_share
    by_eye = m.groupby("eye") if "eye" in m else m
    # the step that takes a one-frame jump back is the other half of the same tracking hop
    m["undoes_the_last"] = by_eye["undone"].shift(1, fill_value=False) & (
        by_eye["end_row"].shift(1) == m["before_row"]
    )
    m["below_trust_limit"] = m["size_deg"] < s.trust_limit_deg

    tests = {
        "near_gap": ("artifact", "lost frame beside it"),
        "no_real_size": ("artifact", "no real size"),
        "pupil_size_jump": ("suspect", "pupil size jumps"),
        "undone": ("suspect", "one-frame jump, undone in the next"),
        "undoes_the_last": ("suspect", "undoes a one-frame jump"),
        "below_trust_limit": ("small", "below the trust limit"),
    }
    quality = np.full(len(m), "good", dtype=object)
    reason = np.full(len(m), "", dtype=object)
    for test, (verdict, words) in tests.items():
        failed = m[test].to_numpy(bool)
        quality[failed & (quality == "good")] = verdict
        reason[failed] = [f"{r}; {words}" if r else words for r in reason[failed]]
    m["quality"], m["reason"], m["counted"] = quality, reason, quality == "good"
    return m


def find_block_movements(
    left: pd.DataFrame, right: pd.DataFrame, settings: Settings | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both eyes, one table each for movements and samples, with an ``eye`` column (L, R).

    The movement table also says which movements were set aside, and why.
    """
    out = [find_movements(trace, settings) for trace in (left, right)]
    tables = []
    for i in (0, 1):
        for eye, found in zip("LR", out):
            found[i].insert(0, "eye", eye)
            found[i].attrs = {}
        tables.append(pd.concat([out[0][i], out[1][i]], ignore_index=True))
    return set_aside(tables[0], settings), tables[1]
