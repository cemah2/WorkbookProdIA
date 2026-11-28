import math

import pandas as pd
import pytest

from maintenance.features import add_features


def test_engineered_values():
    X = pd.DataFrame(
        {
            "air_temperature_k": [298.1],
            "process_temperature_k": [308.6],
            "rotational_speed_rpm": [1551.0],
            "torque_nm": [42.8],
            "tool_wear_min": [10.0],
        }
    )
    out = add_features(X)
    assert out.loc[0, "temperature_gap_k"] == pytest.approx(10.5)
    assert out.loc[0, "power_w"] == pytest.approx(42.8 * 1551 * 2 * math.pi / 60)  # 6951.6 W
    assert out.loc[0, "strain_nm_min"] == pytest.approx(428.0)


def test_input_is_not_modified(readings):
    before = readings.copy()
    add_features(readings)
    pd.testing.assert_frame_equal(readings, before)
