"""P05 · A training configuration, typed and validated with dataclasses (P05.8, reference)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml


def _check_int(name: str, value: Any, minimum: int) -> None:
    """An int (never a bool, which is a subclass of int) >= minimum."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {type(value).__name__} {value!r}")
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")


@dataclass(frozen=True)
class ModelConfig:
    """Hyperparameters of the random forest (see the stub for the rules)."""

    n_estimators: int = 100
    max_depth: int | None = None
    min_samples_leaf: int = 1

    def __post_init__(self) -> None:
        _check_int("model.n_estimators", self.n_estimators, 1)
        if self.max_depth is not None:
            _check_int("model.max_depth", self.max_depth, 1)
        _check_int("model.min_samples_leaf", self.min_samples_leaf, 1)


@dataclass(frozen=True)
class DataConfig:
    """How the data are split (see the stub for the rules)."""

    test_size: float = 0.25
    stratify: bool = True

    def __post_init__(self) -> None:
        size = self.test_size
        if isinstance(size, bool) or not isinstance(size, (int, float)):
            raise TypeError(f"data.test_size must be a number, got {type(size).__name__} {size!r}")
        if not 0 < size < 1:
            raise ValueError(f"data.test_size must be strictly between 0 and 1, got {size}")
        if not isinstance(self.stratify, bool):
            raise TypeError(f"data.stratify must be a bool, got {self.stratify!r}")


@dataclass(frozen=True)
class TrainConfig:
    """The whole configuration of a training run (see the stub for the rules)."""

    seed: int = 0
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)

    def __post_init__(self) -> None:
        _check_int("seed", self.seed, 0)


def _set(tree: dict[str, Any], dotted: str, value: Any) -> None:
    """Set tree["a"]["b"] = value for dotted = "a.b"; the key must already exist."""
    *parents, leaf = dotted.split(".")
    node = tree
    for part in parents:
        if not isinstance(node.get(part), dict):
            raise KeyError(dotted)
        node = node[part]
    if leaf not in node or isinstance(node[leaf], dict):
        raise KeyError(dotted)  # unknown key, or a whole section replaced by a value
    node[leaf] = value


def _flatten(tree: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in tree.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(_flatten(value, name + "."))
        else:
            flat[name] = value
    return flat


def load_config(path: Path | None = None, overrides: Sequence[str] = ()) -> TrainConfig:
    """Defaults, then the YAML file, then the overrides (see the stub)."""
    tree = asdict(TrainConfig())  # the defaults, as nested dicts
    if path is not None:
        loaded = yaml.safe_load(Path(path).read_text()) or {}
        for dotted, value in _flatten(loaded).items():
            _set(tree, dotted, value)
    for item in overrides:
        dotted, sep, raw = item.partition("=")
        if not sep:
            raise ValueError(f"an override is 'key=value', got {item!r}")
        _set(tree, dotted.strip(), yaml.safe_load(raw))
    # The constructors validate everything (__post_init__).
    return TrainConfig(
        seed=tree["seed"], data=DataConfig(**tree["data"]), model=ModelConfig(**tree["model"])
    )
