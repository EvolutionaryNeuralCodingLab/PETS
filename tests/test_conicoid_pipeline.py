"""Writing conicoid angles next to the eye table."""

from __future__ import annotations

import pandas as pd

from eye_tracking_system_tools.preprocessing.calculate_conicoid_angles import (
    append_conicoid_angle_data,
)


def test_append_conicoid_angle_data_is_idempotent():
    eye = pd.DataFrame(
        {
            "OE_timestamp": [0, 100, 200],
            "center_x": [1.0, 2.0, 3.0],
        }
    )
    angles = pd.DataFrame(
        {
            "OE_timestamp": [0, 100, 200],
            "c_phi": [1.0, 2.0, 3.0],
            "c_theta": [-1.0, 0.0, 1.0],
            "c_nx": [0.1, 0.2, 0.3],
            "c_ny": [0.0, 0.0, 0.0],
            "c_nz": [-1.0, -1.0, -1.0],
        }
    )
    once = append_conicoid_angle_data(eye, angles)
    twice = append_conicoid_angle_data(once, angles)
    assert list(twice.columns).count("c_phi") == 1
    pd.testing.assert_series_equal(twice["c_phi"], angles["c_phi"], check_names=False)
