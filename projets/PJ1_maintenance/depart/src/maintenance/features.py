"""Physics-based features: what makes a milling machine fail is often a combination."""

import pandas as pd


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Return a COPY of X with three engineered columns (X itself is not modified).

    - temperature_gap_k: process_temperature_k minus air_temperature_k;
    - power_w: mechanical power in watts, torque_nm x angular speed in rad/s, where the
      angular speed is rotational_speed_rpm x 2 pi / 60;
    - strain_nm_min: torque_nm x tool_wear_min.

    Example: torque 42.8 N.m at 1551 rpm gives a power of about 6951.6 W.
    """
    raise NotImplementedError("PJ1 J2: add_features")
