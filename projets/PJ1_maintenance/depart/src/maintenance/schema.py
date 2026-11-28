"""What a valid machine reading is: ONE place for the rules, used by training and by the API.

The training data are checked with pandera (validate), the API requests with pydantic
(maintenance.api): both must read the bounds below, so they can never disagree.
"""

MACHINE_TYPES = ("L", "M", "H")  # product quality variant: low, medium, high

# TODO (J1): the physically plausible bounds (low, high) of each sensor. Choose them WIDER
# than what the dataset contains: a value outside them is a broken sensor or a typo, not an
# unusual machine. Write in your README why you chose them.
RANGES: dict[str, tuple[float, float]] = {
    "air_temperature_k": (0.0, 0.0),
    "process_temperature_k": (0.0, 0.0),
    "rotational_speed_rpm": (0.0, 0.0),
    "torque_nm": (0.0, 0.0),
    "tool_wear_min": (0.0, 0.0),
}

FEATURES = ["type", *RANGES]  # the model's inputs, in this order
TARGET = "failure"
# The failure modes are recorded BECAUSE the machine failed: using them is a leak.
LEAKY = ["twf", "hdf", "pwf", "osf", "rnf"]


def dataset_schema():
    """The pandera schema of the cleaned dataset (column names: see data.COLUMNS).

    Contract:
    - udi: integer, unique;
    - type: one of MACHINE_TYPES;
    - each sensor of RANGES: a float within its bounds (Check.between), with coerce=True:
      the column is CONVERTED to the declared type before the checks (speed and tool wear are
      integers in the file; without coerce, pandera refuses them as "not float64");
    - failure and the five LEAKY columns: 0 or 1;
    - other columns (product_id) are allowed (strict=False).
    Import pandera INSIDE this function (`import pandera.pandas as pa`), not at the top of the
    file: the API image does not install pandera (P04 §7 for pandera).
    """
    raise NotImplementedError("PJ1 J1: dataset_schema")


def validate(df):
    """Return df if every rule holds; raise pandera's SchemaErrors listing ALL the failures."""
    return dataset_schema().validate(df, lazy=True)
