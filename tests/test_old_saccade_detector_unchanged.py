"""The old saccade detector must keep giving exactly what it gives today.

The paper rests on it, and a new detector is being built beside it. One test runs
everywhere, on a small made-up trace. The others need the two sample blocks
(``~/sample_data``, or ``PETS_SAMPLE_DATA``) and are skipped without them.
They only read the blocks.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

import old_detector_fingerprint as old
from eye_tracking_system_tools.analysis.saccade_events import (
    create_saccade_events_with_direction_segmentation_robust as detect_old,
)


@pytest.fixture(autouse=True)
def _this_checkout():
    assert old.imported_from_this_folder(), (
        "PETS is imported from another folder, so this would test the wrong code. "
        f"Set PYTHONPATH to {old.REPO / 'src'}."
    )


def made_up_trace() -> pd.DataFrame:
    """Steps in degrees per frame, one case after another, still frames between."""
    steps = [
        *[(0, 0)] * 3,
        (2, 0), (3, 0), (1, 0), (0.2, 0), *[(0, 0)] * 3,  # a plain movement
        (0, 4), (0, 3), (0, -2), (0, -1.5), *[(0, 0)] * 3,  # out and back: cut in two
        (5, 0), *[(0, 0)] * 3,  # one-frame jump: dropped, no size after its first frame
        (0, 2), (0, 2), (np.nan, np.nan), *[(0, 0)] * 3,  # tracking lost at the end
        (1, 1), (1, 1),  # still moving when the recording ends: dropped
    ]
    d = np.array(steps, dtype=float)
    pos = np.nancumsum(d, axis=0)
    pos[np.isnan(d)] = np.nan
    n = len(pos)
    return pd.DataFrame(
        {
            "k_phi": pos[:, 0],
            "k_theta": pos[:, 1],
            "center_x": 10 * pos[:, 0],
            "center_y": 10 * pos[:, 1],
            "OE_timestamp": np.arange(n) * 320.0,
            "ms_axis": np.arange(n) * 16.0,
            "pupil_diameter": 30.0,
        }
    )


def test_made_up_trace():
    _, ev = detect_old(made_up_trace(), 0.8)
    got = [
        (int(r.saccade_start_ind), int(r.saccade_end_ind), round(r.net_angular_disp, 9),
         round(r.overall_angle_deg, 9), round(r.peak_velocity, 9))
        for r in ev.itertuples()
    ]
    # start, end, size, direction, top speed: as the detector gives them, faults included.
    # Compared as text, because a missing size (nan) is never equal to itself.
    assert str(got) == str(
        [
            (3, 6, 4.2, 0.0, 3.0),
            (10, 11, 3.0, 90.0, 4.0),
            (11, 14, 3.5, 270.0, 3.0),
            (21, 23, float("nan"), float("nan"), 2.0),
        ]
    )


def _saved() -> dict:
    return json.loads(old.FINGERPRINT.read_text())


@pytest.mark.parametrize("animal", list(old.BLOCKS))
def test_sample_block(animal):
    if not (old.block_path(animal) / "analysis").is_dir():
        pytest.skip(f"sample block {animal} is not on this computer")
    saved = _saved()["blocks"][animal]
    now = old.fingerprint(animal, old.detect(animal))
    assert now["inputs"] == saved["inputs"], "the eye data changed, not the detector"
    assert {k: now[k] for k in ("events", "left", "right", "pairs")} == {
        k: saved[k] for k in ("events", "left", "right", "pairs")
    }
    changed = [c for c in saved["columns"] if now["columns"].get(c) != saved["columns"][c]]
    assert not changed, f"values changed in: {changed}"
    assert list(now["columns"]) == list(saved["columns"])


def test_defaults_are_the_paper_settings():
    """Without a settings file the detector must still use the paper's numbers."""
    from eye_tracking_system_tools.analysis.param_tune import saccade_params_from_dict

    assert saccade_params_from_dict({}) == saccade_params_from_dict(old.SETTINGS)
