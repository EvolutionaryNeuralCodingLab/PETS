"""Eye angle and pupil size over the whole block, for the live plots (no window code)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from eye_tracking_system_tools.analysis.eye_trace_io import resolve_eye_csv
from eye_tracking_system_tools.annotation.shared.eye_csv_resolver import (
    detect_pupil_column,
    pupil_values,
)

# Column of the eye table for each plotted quantity. In the eye video, k_phi follows the pupil's
# sideways movement and k_theta its up-down movement.
ANGLES = {"horizontal": "k_phi", "vertical": "k_theta"}
QUANTITIES = ("horizontal", "vertical", "pupil")


@dataclass
class EyeTrace:
    """One eye. A quantity the block does not have is left out of ``values``."""

    ms: np.ndarray
    values: dict[str, np.ndarray] = field(default_factory=dict)
    source: str = ""

    def around(self, quantity: str, ms: float, half_ms: float):
        """(time relative to ``ms``, values) within ``half_ms`` of it."""
        a = int(np.searchsorted(self.ms, ms - half_ms, side="left"))
        b = int(np.searchsorted(self.ms, ms + half_ms, side="right"))
        return self.ms[a:b] - ms, self.values[quantity][a:b]


def trace_from_table(df: pd.DataFrame | None, source: str = "") -> EyeTrace | None:
    if df is None or "ms_axis" not in df.columns:
        return None
    df = df[np.isfinite(pd.to_numeric(df["ms_axis"], errors="coerce"))].sort_values("ms_axis")
    values = {}
    for quantity, col in ANGLES.items():
        if col in df.columns:
            values[quantity] = pd.to_numeric(df[col], errors="coerce").to_numpy(float)
    spec = detect_pupil_column(df)
    pupil = pupil_values(df, spec) if spec else None
    if pupil is not None:
        values["pupil"] = pupil.to_numpy(float)
    if not values:
        return None
    return EyeTrace(df["ms_axis"].to_numpy(float), values, source)


def load_eye_traces(session) -> dict[str, EyeTrace]:
    """``{"left": ..., "right": ...}``; an eye without usable data is missing.

    Angles come from the same file the saccade analysis reads. Before the Kerr step there is none,
    and the block's ellipse table still gives the pupil size.
    """
    analysis = Path(session.block_path) / "analysis"
    out = {}
    for side, ellipses in (("left", session.le_ellipse_df), ("right", session.re_ellipse_df)):
        trace = None
        try:
            path = resolve_eye_csv(analysis, side).path
            trace = trace_from_table(pd.read_csv(path), path.name)
        except (OSError, ValueError):  # no such file yet, or not readable as a table
            pass
        trace = trace or trace_from_table(ellipses, "ellipse table")
        if trace is not None:
            out[side] = trace
    return out
