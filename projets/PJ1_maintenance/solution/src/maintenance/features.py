"""Physics-based features: what makes a milling machine fail is often a combination."""

import numpy as np
import pandas as pd


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of X with three engineered columns.

    - temperature_gap_k: process minus air temperature (heat dissipation);
    - power_w: mechanical power, torque x angular speed (rpm x 2 pi / 60), in watts;
    - strain_nm_min: torque x tool wear, the overstrain of the tool.
    """
    X = X.copy()
    X["temperature_gap_k"] = X["process_temperature_k"] - X["air_temperature_k"]
    X["power_w"] = X["torque_nm"] * X["rotational_speed_rpm"] * 2 * np.pi / 60
    X["strain_nm_min"] = X["torque_nm"] * X["tool_wear_min"]
    return X
