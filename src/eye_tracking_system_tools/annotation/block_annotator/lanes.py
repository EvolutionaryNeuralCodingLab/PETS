"""Which lanes the timeline has for a block, from its signals and the user's settings."""

from __future__ import annotations

import numpy as np

from eye_tracking_system_tools.annotation.block_annotator import detect
from eye_tracking_system_tools.annotation.block_annotator.timefmt import format_time
from eye_tracking_system_tools.annotation.block_annotator.timeline import Lane, Mark

RATE_BIN_MS = 5000.0
# Colours that stay apart for colour-blind eyes and on light and dark backgrounds.
TYPE_COLORS = (
    "#d55e00", "#0072b2", "#009e73", "#cc79a7", "#8c8c8c", "#e69f00", "#56b4e9", "#a07040", "#7a5bc7",
)
TRIAL = "#8fb3d9"
HIT = "#d55e00"
MISS = "#8c8c8c"
LOST = {"left": "#7a5bc7", "right": "#c08a1e"}
HEAD = "#2e9b77"
RATE = "#8c8c8c"
NAMES = {
    "trials": "trials and touches", "head": "head moves", "saccades": "saccade rate",
    "left pupil": "left pupil", "right pupil": "right pupil",
}


def type_color(event_type: str, event_types: list[str]) -> str:
    """The colour of a type goes with its place in the user's list."""
    names = [t.lower() for t in event_types]
    if event_type.lower() in names:
        return TYPE_COLORS[names.index(event_type.lower()) % len(TYPE_COLORS)]
    return MISS


def signal_lanes(signals, settings, end_ms: float) -> tuple[list[Lane], str]:
    """The lanes with data, and one line that says which are missing and why."""
    lanes = []
    if signals.trials or signals.touches:
        marks = [
            Mark(t.start_ms, min(t.end_ms, end_ms), TRIAL,
                 f"{t.label or f'trial {t.number}'}, from {format_time(t.start_ms)}")
            for t in signals.trials
        ]
        marks += [
            Mark(t.ms, t.ms, HIT if t.hit else MISS,
                 f"Screen touch, {'hit' if t.hit else 'miss'}, trial {t.trial}, {format_time(t.ms, 2)}")
            for t in signals.touches
        ]
        lanes.append(Lane("Trials and touches", marks, tip="Blue: a bug is on the screen. Line: a touch."))
    for side, found in detect.lost_spans(signals, settings).items():
        if found:
            lanes.append(Lane(
                f"{side.capitalize()} pupil lost",
                [Mark(a, b, LOST[side], f"{side} pupil lost for {b - a:.0f} ms") for a, b in found],
                tip="Where the tracking found no pupil: a blink, or bad tracking.",
            ))
    moves = detect.head_moves(signals, settings)
    if moves:
        lanes.append(Lane(
            "Head moves",
            [Mark(a, b, HEAD, f"Head move, {(b - a) / 1000:.1f} s") for a, b in moves],
            tip=f"The head turns faster than {settings.head_speed:g} °/s.",
        ))
    if signals.saccades_ms is not None and len(signals.saccades_ms):
        edges = np.arange(0.0, end_ms + RATE_BIN_MS, RATE_BIN_MS)
        rate = np.histogram(signals.saccades_ms, edges)[0] * 60000.0 / RATE_BIN_MS
        lanes.append(Lane(
            "Saccade rate (uncorrected)", curve=(edges, rate), color=RATE,
            tip=f"Highest: {rate.max():.0f} per minute. Uncorrected: the present detector counts too "
                "many saccades, so compare parts of the block and do not use the numbers.",
        ))
    why = "; ".join(f"{NAMES.get(k, k)} ({v})" for k, v in signals.missing.items())
    return lanes, f"Not in this block: {why}" if why else ""
