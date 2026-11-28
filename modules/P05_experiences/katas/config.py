"""P05 · A training configuration, typed and validated with dataclasses (P05.8).

Complete the three __post_init__ methods and load_config in YOUR copy
(mon_travail/P05_experiences/katas/config.py), then run:

    python -m pytest modules/P05_experiences/tests/test_config.py -q
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters of the random forest.

    Rules (checked in __post_init__, which dataclass calls at the end of __init__):
    - n_estimators: an int >= 1;
    - max_depth: None (no limit) or an int >= 1;
    - min_samples_leaf: an int >= 1.
    A value of the wrong type raises TypeError (an int field refuses a float, a str and a
    bool); a value of the right type but out of range raises ValueError. Each message names
    the field, for example "model.n_estimators must be >= 1, got 0".
    """

    n_estimators: int = 100
    max_depth: int | None = None
    min_samples_leaf: int = 1

    def __post_init__(self) -> None:
        raise NotImplementedError("P05.8")


@dataclass(frozen=True)
class DataConfig:
    """How the data are split.

    Rules: test_size is a number (an int or a float, not a bool) strictly between 0 and 1;
    stratify is a bool. Same exceptions as ModelConfig.
    """

    test_size: float = 0.25
    stratify: bool = True

    def __post_init__(self) -> None:
        raise NotImplementedError("P05.8")


@dataclass(frozen=True)
class TrainConfig:
    """The whole configuration of a training run.

    Rules: seed is an int (not a bool) >= 0. Same exceptions as ModelConfig.
    """

    seed: int = 0
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    def __post_init__(self) -> None:
        raise NotImplementedError("P05.8")


def load_config(path: Path | None = None, overrides: Sequence[str] = ()) -> TrainConfig:
    """Build a TrainConfig from the defaults, then a YAML file, then command-line overrides.

    Parameters
    ----------
    path : Path or None
        A YAML file with some or all of the keys, nested like the dataclasses, e.g.
            seed: 3
            model:
              n_estimators: 200
        Keys absent from the file keep their default value. None: no file.
    overrides : sequence of str
        Strings "dotted.key=value", applied in order, after the file, e.g.
        ["model.max_depth=8", "data.test_size=0.2"]. Each value is read with
        yaml.safe_load, so "8" gives the int 8, "0.2" the float 0.2, "null" gives None,
        "true" gives True.

    Returns
    -------
    TrainConfig
        Validated: an invalid value raises the TypeError or ValueError of __post_init__.

    Raises
    ------
    KeyError
        For an unknown key, in the file or in an override; the message names the dotted key,
        e.g. "model.n_estimator".
    ValueError
        For an override without "=".

    Examples
    --------
    >>> load_config(overrides=["model.max_depth=8"]).model.max_depth
    8
    """
    raise NotImplementedError("P05.8")
