import pandera.errors
import pytest

from maintenance.api import MachineReading
from maintenance.schema import FEATURES, LEAKY, RANGES, TARGET, validate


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


def test_duplicated_ids_are_reported(readings):
    broken = readings.copy()
    broken.loc[5, "udi"] = broken.loc[4, "udi"]
    with pytest.raises(pandera.errors.SchemaErrors, match="udi"):
        validate(broken)


def test_the_model_never_sees_the_failure_modes_nor_the_identifiers():
    assert not set(LEAKY) & set(FEATURES)
    assert not {"udi", "product_id"} & set(FEATURES)
    assert TARGET not in FEATURES


def test_api_and_training_share_the_same_rules():
    assert list(MachineReading.model_fields) == FEATURES
    for name, (low, high) in RANGES.items():
        bounds = {type(m).__name__: m for m in MachineReading.model_fields[name].metadata}
        assert (bounds["Ge"].ge, bounds["Le"].le) == (low, high), name
