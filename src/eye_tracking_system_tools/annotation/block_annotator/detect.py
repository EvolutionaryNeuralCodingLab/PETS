"""Moments worth a look, found in what the block already recorded (no window code).

``read_signals`` reads the block once. ``suggest`` turns the signals and the user's settings into
suggestions, and is quick enough to run again on every change of a setting.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from eye_tracking_system_tools.ephys_analysis.blocks import AnalysisError, Block
from eye_tracking_system_tools.ephys_analysis.events import arena_events
from eye_tracking_system_tools.ephys_analysis.imu import head_speed

# Detectors, as they are named in the window and in the files.
TOUCH = "screen touch"
DETECTION = "head move after bug"
PUPIL = "pupil lost"
HEAD = "head move"
DETECTORS = (TOUCH, DETECTION, PUPIL, HEAD)

SIDES = ("left", "right")
HEAD_SMOOTH_ROWS = 15  # median over this many sensor rows (one per arena frame)
HOLE_STEPS = 5  # samples further apart than this many steps have a hole between them

Span = tuple[float, float]


@dataclass(frozen=True)
class DetectSettings:
    pupil_min_ms: float = 100.0
    pupil_join_ms: float = 100.0
    pupil_eyes: str = "either"  # or "both"
    head_speed: float = 30.0  # deg/s
    head_min_ms: float = 200.0
    head_join_ms: float = 1000.0
    head_review: bool = False  # also suggest the head moves that follow no bug
    detection_max_ms: float = 0.0  # 0 = until the strike, or the end of the trial
    touch_type: str = "Screen strike"
    detection_type: str = "Prey detection"
    loop_extra_ms: float = 500.0
    loop_speed: float = 0.25

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DetectSettings:
        """Unknown names are left out, and a value of the wrong kind gives the default."""
        good = {}
        for f in fields(cls):
            if f.name not in data:
                continue
            value, kind = data[f.name], type(f.default)
            if kind is float and isinstance(value, (int, float)) and not isinstance(value, bool):
                good[f.name] = float(value)
            elif type(value) is kind:
                good[f.name] = value
        if good.get("pupil_eyes") not in (None, "either", "both"):
            del good["pupil_eyes"]
        return cls(**good)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def of(self, detector: str) -> dict[str, Any]:
        """The settings that shaped this detector's suggestions, to keep with an event."""
        names = {
            TOUCH: (),
            DETECTION: ("head_speed", "head_min_ms", "head_join_ms", "detection_max_ms"),
            PUPIL: ("pupil_min_ms", "pupil_join_ms", "pupil_eyes"),
            HEAD: ("head_speed", "head_min_ms", "head_join_ms"),
        }[detector]
        return {n: getattr(self, n) for n in names}


@dataclass(frozen=True)
class Trial:
    number: int
    start_ms: float
    end_ms: float
    label: str = ""


@dataclass(frozen=True)
class Touch:
    ms: float
    trial: int
    hit: bool


@dataclass
class BlockSignals:
    end_ms: float = 0.0
    trials: list[Trial] = field(default_factory=list)
    touches: list[Touch] = field(default_factory=list)
    lost: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)  # ms, lost?
    head: tuple[np.ndarray, np.ndarray] | None = None  # ms, deg/s (smoothed)
    saccades_ms: np.ndarray | None = None
    missing: dict[str, str] = field(default_factory=dict)  # what is not there, and why


@dataclass(frozen=True)
class Suggestion:
    detector: str
    event_type: str  # "" = the user chooses one on accepting
    timepoint_ms: float
    start_ms: float
    end_ms: float
    note: str = ""
    settings: dict[str, Any] = field(default_factory=dict)
    status: str = "open"  # or "rejected"; an accepted one is an event
    decided_at: str = ""
    found: tuple[float, float, float] | None = None  # time, start, end before the user moved them

    @property
    def key(self) -> str:
        return f"{self.detector}@{self.as_found[0]:.1f}"

    @property
    def as_found(self) -> tuple[float, float, float]:
        return self.found or (self.timepoint_ms, self.start_ms, self.end_ms)

    def changed(self, **values) -> Suggestion:
        return replace(self, found=self.as_found, **values)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["found"] = list(self.as_found)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Suggestion:
        names = {f.name for f in fields(cls)}
        values = {k: v for k, v in data.items() if k in names}
        if values.get("found"):
            values["found"] = tuple(float(v) for v in values["found"])
        return cls(**values)


# ------------------------------------------------------------------ spans of time

def spans(ms: np.ndarray, on: np.ndarray, min_ms: float, join_ms: float) -> list[Span]:
    """Where ``on`` holds for at least ``min_ms``; two of them closer than ``join_ms`` are one."""
    on = np.asarray(on, bool)
    if not on.any():
        return []
    step = float(np.median(np.diff(ms))) if len(ms) > 1 else 0.0  # a sample lasts until the next
    # A run also ends where samples are missing: nothing is known about the time between.
    hole = np.r_[np.diff(ms) > HOLE_STEPS * step, True]
    first = np.flatnonzero(on & np.r_[True, ~on[:-1] | hole[:-1]])
    last = np.flatnonzero(on & (np.r_[~on[1:], True] | hole))
    runs = [(float(ms[a]), float(ms[b]) + step) for a, b in zip(first, last)]
    return join([r for r in runs if r[1] - r[0] >= min_ms], join_ms)


def join(runs: Iterable[Span], join_ms: float) -> list[Span]:
    out: list[Span] = []
    for a, b in sorted(runs):
        if out and a - out[-1][1] < join_ms:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def common(one: list[Span], other: list[Span]) -> list[Span]:
    pairs = ((max(a, c), min(b, d)) for a, b in one for c, d in other)
    return sorted((a, b) for a, b in pairs if b > a)


# ------------------------------------------------------------------ reading a block

def read_signals(block_path: Path) -> BlockSignals:
    """Everything the suggestions need. What a block lacks is named, no error.

    The saccades are only for the timeline and take much longer: see ``saccade_times``.
    """
    path = Path(block_path)
    block = Block(path.parents[2], path.parents[1].name, path.parent.name,
                  path.name.removeprefix("block_"))
    out = BlockSignals()
    _read_pupils(path / "analysis", out)
    if block.path == path:
        _read_arena(block, out)
        _read_head(block, out)
    else:
        out.missing["trials"] = out.missing["head"] = "the folder is not named block_<number>"
    return out


READ_ERRORS = (AnalysisError, OSError, ValueError, KeyError, TypeError, AttributeError, IndexError)


def _read_pupils(analysis: Path, out: BlockSignals) -> None:
    for side in SIDES:
        try:
            df = pd.read_csv(
                analysis / f"{side}_eye_data.csv", usecols=["ms_axis", "eye_frame", "center_x"]
            )
        except FileNotFoundError:
            out.missing[f"{side} pupil"] = "no tracked eye data"
            continue
        except READ_ERRORS as e:
            out.missing[f"{side} pupil"] = str(e)
            continue
        df = df[df["eye_frame"].notna() & df["ms_axis"].notna()].sort_values("ms_axis")
        out.lost[side] = (df["ms_axis"].to_numpy(float), df["center_x"].isna().to_numpy())


def _read_arena(block: Block, out: BlockSignals) -> None:
    try:
        ev = arena_events(block)
    except READ_ERRORS as e:
        out.missing["trials"] = str(e)
        return
    if not len(ev):
        out.missing["trials"] = "no arena log"
        return
    ev = ev[np.isfinite(ev["ms"].astype(float))]
    ends = ev[ev["kind"] == "trial_end"].groupby("trial")["ms"].min()
    starts = ev[ev["kind"] == "trial_start"].sort_values("ms")
    following = list(starts["ms"][1:]) + [np.inf]
    for (_, r), nxt in zip(starts.iterrows(), following):
        out.trials.append(
            Trial(int(r["trial"]), float(r["ms"]), float(ends.get(r["trial"], nxt)), str(r["label"]))
        )
    for _, r in ev[ev["kind"].isin(("strike_hit", "strike_miss"))].iterrows():
        out.touches.append(Touch(float(r["ms"]), int(r["trial"]), r["kind"] == "strike_hit"))


def _read_head(block: Block, out: BlockSignals) -> None:
    try:
        got = head_speed(block)
    except READ_ERRORS as e:
        out.missing["head"] = str(e)
        return
    if got is None or not len(got[0]):
        out.missing["head"] = "no head sensor file"
        return
    ms, speed = got
    out.head = (ms, pd.Series(speed).rolling(HEAD_SMOOTH_ROWS, center=True).median().to_numpy())


# ------------------------------------------------------------------ suggestions

def lost_spans(signals: BlockSignals, s: DetectSettings) -> dict[str, list[Span]]:
    return {
        side: spans(ms, lost, s.pupil_min_ms, s.pupil_join_ms)
        for side, (ms, lost) in signals.lost.items()
    }


def head_moves(signals: BlockSignals, s: DetectSettings) -> list[Span]:
    if signals.head is None:
        return []
    ms, speed = signals.head
    with np.errstate(invalid="ignore"):
        return spans(ms, speed > s.head_speed, s.head_min_ms, s.head_join_ms)


def suggest(signals: BlockSignals, s: DetectSettings, half_ms: float) -> list[Suggestion]:
    """Suggestions in order of time. ``half_ms`` is how far a moment reaches to each side."""
    out = []

    def moment(detector, event_type, ms, note):
        out.append(
            Suggestion(detector, event_type, ms, ms - half_ms, ms + half_ms, note, s.of(detector))
        )

    for t in signals.touches:
        moment(TOUCH, s.touch_type, t.ms, f"trial {t.trial}, {'hit' if t.hit else 'miss'}")

    moves = head_moves(signals, s)
    used = set()
    for trial in signals.trials:
        limit = min([trial.end_ms] + [t.ms for t in signals.touches if t.ms >= trial.start_ms])
        if s.detection_max_ms > 0:
            limit = min(limit, trial.start_ms + s.detection_max_ms)
        first = next((m for m in moves if trial.start_ms <= m[0] <= limit), None)
        if first is not None:
            used.add(first)
            after = (first[0] - trial.start_ms) / 1000
            moment(DETECTION, s.detection_type, first[0],
                   f"trial {trial.number}, {after:.2f} s after the bug appeared")

    lost = lost_spans(signals, s)
    if s.pupil_eyes == "both":
        gaps = [g for g in common(lost.get("left", []), lost.get("right", []))
                if g[1] - g[0] >= s.pupil_min_ms]
    else:
        gaps = join([g for one in lost.values() for g in one], s.pupil_join_ms)
    for a, b in gaps:
        eyes = [side for side, one in lost.items() if any(c < b and d > a for c, d in one)]
        which = "both eyes" if len(eyes) == 2 else f"{eyes[0]} eye"
        out.append(Suggestion(PUPIL, "", 0.5 * (a + b), a, b, which, s.of(PUPIL)))

    if s.head_review:
        for a, b in moves:
            if (a, b) not in used:
                out.append(Suggestion(HEAD, "", a, a, b, "", s.of(HEAD)))
    return sorted(out, key=lambda x: x.timepoint_ms)


def still_open(found: list[Suggestion], decided: Iterable[tuple[str, float, float]]) -> list[Suggestion]:
    """``found`` without what was decided before, also under other settings.

    ``decided``: (detector, start, end) as they were found then. A suggestion is the same one when
    at least half of it lies in a decided one of the same detector.
    """
    decided = list(decided)

    def same(x: Suggestion) -> bool:
        _, a, b = x.as_found
        half = 0.5 * (b - a)
        return any(
            detector == x.detector and min(b, d) - max(a, c) >= half for detector, c, d in decided
        )

    return [x for x in found if not same(x)]
