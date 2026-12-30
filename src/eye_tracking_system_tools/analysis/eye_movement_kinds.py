"""Name the kind of every eye movement that ``eye_movements.py`` found, and say why.

The kinds, in the order they are decided; the first that fits is the kind:

1. ``artifact`` and ``suspect``: set aside before (``eye_movements.set_aside``).
2. ``compensation``: the eye makes up for the head. The head turns, the eye goes the way that
   makes up for it, and the turn is large enough to explain a fair share of the movement.
3. ``return, head unknown``: goes back, slower, right after a fast movement, where there is no
   head rotation data to say why.
4. ``unclear``: goes back in the same way, but the head did not turn so as to explain it.
5. ``saccade``: any other movement with a fast part. ``head`` says how it went with the head.
   ``one_eye_only`` marks those during which the other eye was tracked and stood still.
6. ``slow drift``: any other movement. It never crosses the threshold.

Everything is decided from measurements that stay in the table, so a limit can change without
finding the movements, or learning the head link, again (``decide``).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from eye_tracking_system_tools.analysis.eye_movements import (
    Settings,
    _turn,
    find_block_movements,
)
from eye_tracking_system_tools.analysis.head_turn import Head, Link

KINDS = (
    "saccade",
    "compensation",
    "return, head unknown",
    "slow drift",
    "unclear",
    "suspect",
    "artifact",
)


def add_head(movements: pd.DataFrame, traces: dict, head: Head | None) -> pd.DataFrame:
    """How far the head turned during each movement, and what would have made up for it.

    ``head_turn_deg`` is empty without head data; ``angle_to_compensation_deg`` is 0 when the
    eye goes exactly against the head and 180 when it goes with it;
    ``compensation_share`` is the size that would make up for the turn, over the real size.
    """
    m = movements.copy()
    for c in ("head_turn_deg", "angle_to_compensation_deg", "compensation_share"):
        m[c] = np.nan
    if head is None:
        return m
    for eye, trace in traces.items():
        mine = m["eye"] == eye
        q = m[mine]
        turn, make_up = Link(trace, q, head).compensation(q["before_ms"], q["end_ms"])
        way = np.degrees(np.arctan2(make_up[:, 1], make_up[:, 0]))
        m.loc[mine, "head_turn_deg"] = turn
        m.loc[mine, "angle_to_compensation_deg"] = _turn(way, q["direction_deg"])
        m.loc[mine, "compensation_share"] = np.hypot(*make_up.T) / q["size_deg"]
    return m


def add_before(movements: pd.DataFrame, settings: Settings | None = None) -> pd.DataFrame:
    """Against the last fast movement of the same eye (of a trusted size): how long since it
    ended, how far the direction turned, and how the top speeds compare."""
    s = settings or Settings()
    m = movements.copy()
    cols = ("since_fast_ms", "turn_from_fast_deg", "speed_over_fast")
    new = {c: np.full(len(m), np.nan) for c in cols}
    for _, q in m.reset_index(drop=True).groupby("eye"):
        last = None
        for r in q.sort_values("start_row").itertuples():
            if last is not None:
                new["since_fast_ms"][r.Index] = r.before_ms - last.end_ms
                new["turn_from_fast_deg"][r.Index] = _turn(r.direction_deg, last.direction_deg)
                new["speed_over_fast"][r.Index] = r.top_speed_deg_s / last.top_speed_deg_s
            if r.crosses_threshold and r.size_deg >= s.trust_limit_fast_deg:
                last = r
    return m.assign(**new)


def add_other_eye(movements: pd.DataFrame, traces: dict) -> pd.DataFrame:
    """What the other eye did meanwhile: ``moved``, ``still`` or ``not tracked``.

    Matched by overlap in time with any movement of the other eye, those set aside included;
    with several, the one that overlaps longest. ``not tracked``: nothing overlaps, and a frame
    of the other eye is missing during the movement.
    """
    m = movements.reset_index(drop=True)
    out = pd.DataFrame(
        {
            "other_eye": pd.Series("still", index=m.index, dtype=object),
            "other_movement": pd.array([pd.NA] * len(m), dtype="Int64"),
            "other_overlap_ms": 0.0,
            "other_quality": pd.Series("", index=m.index, dtype=object),
        }
    )
    for eye, other in (("L", "R"), ("R", "L")):
        q = m[m["eye"] == other].sort_values("start_row")
        t0, t1 = q["before_ms"].to_numpy(), q["end_ms"].to_numpy()
        lost = np.r_[0, np.cumsum(traces[other][["k_phi", "k_theta"]].isna().any(axis=1))]
        for r in m[m["eye"] == eye].itertuples():
            i = np.searchsorted(t1, r.before_ms, side="right")
            j = np.searchsorted(t0, r.end_ms, side="left")
            if j > i:  # movements of one eye never overlap each other, so i..j are all of them
                shared = np.minimum(t1[i:j], r.end_ms) - np.maximum(t0[i:j], r.before_ms)
                k = i + int(np.argmax(shared))
                out.loc[r.Index] = ["moved", q["movement"].iloc[k], shared.max(), q["quality"].iloc[k]]
            elif lost[int(r.end_row) + 1] > lost[int(r.before_row)]:
                out.loc[r.Index, "other_eye"] = "not tracked"
    return pd.concat([m, out], axis=1)


def decide(movements: pd.DataFrame, settings: Settings | None = None) -> pd.DataFrame:
    """``kind``, ``why`` in words, and ``head``: with, against, across, still or unknown.

    ``one_eye_only`` is a flag to check, not a verdict: such a saccade keeps its quality and is
    counted. On three blocks the video confirmed 28 of 91 of them, against 95 to 99% of those in
    both eyes, so most are tracking errors; but eyes that move separately look the same.
    """
    s = settings or Settings()
    m = movements.copy()
    angle, known = m["angle_to_compensation_deg"], m["angle_to_compensation_deg"].notna()
    turning = known & (m["head_turn_deg"] >= s.head_turns_deg)
    against = turning & (angle <= s.with_or_against_deg)
    along = turning & (angle >= 180.0 - s.with_or_against_deg)
    explains = against & (m["compensation_share"] >= s.compensation_least_share)
    back = (
        (m["since_fast_ms"] <= s.return_within_ms)
        & (m["turn_from_fast_deg"] > s.cut_turn_deg)
        & (m["speed_over_fast"] < 1)
    )
    m["goes_back"] = back
    m["head"] = np.select(
        [~known, ~turning, against, along], ["unknown", "still", "against", "with"], "across"
    )
    fast = m["crosses_threshold"].astype(bool)
    rules = [
        (m["quality"] == "artifact", "artifact", m["reason"]),
        (m["quality"] == "suspect", "suspect", m["reason"]),
        (explains, "compensation", "against the head, and the turn explains it"),
        (back & ~known, "return, head unknown", "goes back, slower, right after a fast one"),
        (back & ~turning, "unclear", "goes back while the head is still"),
        (back & against, "unclear", "goes back against the head, but the turn is too small"),
        (back, "unclear", "goes back, but not against the head"),
        (fast, "saccade", "has a fast part"),
        (~fast, "slow drift", "never crosses the threshold"),
    ]
    m["kind"] = np.select([r[0] for r in rules], [r[1] for r in rules], "")
    m["why"] = np.select([r[0] for r in rules], [r[2] for r in rules], "")
    if "other_eye" in m:
        m["one_eye_only"] = (m["kind"] == "saccade") & (m["other_eye"] == "still")
    return m


def find_and_name(
    left: pd.DataFrame,
    right: pd.DataFrame,
    head: Head | None = None,
    settings: Settings | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The whole way: both eyes' traces in, named movements and their samples out."""
    s = settings or Settings()
    movements, samples = find_block_movements(left, right, s)
    if movements.empty:
        return movements.reindex(columns=["eye", "quality", "kind", "why", "head", "one_eye_only"]), samples
    traces = {"L": left, "R": right}
    m = add_before(add_head(movements, traces, head), s)
    return decide(add_other_eye(m, traces), s), samples
