"""What a valid machine reading is: ONE place for the rules, used by training and by the API.

The training data are checked with pandera (validate), the API requests with pydantic
(maintenance.api): both read the bounds below, so they can never disagree.
"""

MACHINE_TYPES = ("L", "M", "H")  # product quality variant: low, medium, high

# Physically plausible bounds of each sensor, WIDER than the dataset (shown in brackets): a
# value outside them is a broken sensor or a typo, not an unusual machine.
RANGES: dict[str, tuple[float, float]] = {
    # -23 to +77 °C covers any workshop [295.3, 304.5]
    "air_temperature_k": (250.0, 350.0),
    # same scale: the process runs about 10 K above the air [305.7, 313.8]
    "process_temperature_k": (250.0, 350.0),
    # a speed is never negative; 5000 rpm is far above this machine [1168, 2886]
    "rotational_speed_rpm": (0.0, 5000.0),
    # a torque is never negative here; 200 N.m is more than twice the maximum [3.8, 76.6]
    "torque_nm": (0.0, 200.0),
    # minutes of use of the current tool; tools are replaced near 240 min [0, 253]
    "tool_wear_min": (0.0, 500.0),
}

FEATURES = ["type", *RANGES]  # the model's inputs, in this order
TARGET = "failure"
# The failure modes (tool wear, heat dissipation, power, overstrain, random failure) are
# recorded BECAUSE the machine failed: using them to predict the failure is a leak.
LEAKY = ["twf", "hdf", "pwf", "osf", "rnf"]


def dataset_schema():
    """The pandera schema of the cleaned dataset (pandera is imported only for training)."""
    import pandera.pandas as pa  # here, not at the top: pandera is not in the API image

    sensors = {  # coerce=True: convert to float first (speed and wear are integers in the file)
        name: pa.Column(float, pa.Check.between(low, high), coerce=True)
        for name, (low, high) in RANGES.items()
    }
    return pa.DataFrameSchema(
        {
            "udi": pa.Column(int, unique=True),
            "type": pa.Column(str, pa.Check.isin(MACHINE_TYPES)),
            **sensors,
            TARGET: pa.Column(int, pa.Check.isin([0, 1])),
            **{mode: pa.Column(int, pa.Check.isin([0, 1])) for mode in LEAKY},
        },
        strict=False,
    )


def validate(df):
    """Return df if every rule holds; raise pandera's SchemaErrors listing ALL the failures."""
    return dataset_schema().validate(df, lazy=True)
