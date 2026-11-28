"""Contract tests given with the kit: make them pass, then add YOUR tests (see GRILLE.md)."""

import pandera.errors
import pytest

from maintenance.schema import TARGET, validate


def test_valid_data_pass(readings):
    assert len(validate(readings)) == len(readings)


@pytest.mark.parametrize(
    ("column", "value"),
    [("torque_nm", -1.0), ("air_temperature_k", 20.0), ("type", "X"), (TARGET, 2)],
)
def test_invalid_values_are_reported(readings, column, value):
    broken = readings.copy()
    broken.loc[3, column] = value
    with pytest.raises(pandera.errors.SchemaErrors, match=column):
        validate(broken)
