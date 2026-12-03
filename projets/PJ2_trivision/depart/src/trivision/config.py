"""The training configuration: conf/train.yaml plus command-line overrides, checked at start-up.

    cfg = load_config(Path("conf/train.yaml"), ["train.epochs=3", "model.name=trinet"])

An override is ``section.key=value``; the value is read as YAML (``3`` is an int, ``1e-3`` a
float, ``true`` a bool, ``null`` None). An unknown key is an error: a typo must not be ignored.
"""

from dataclasses import asdict, dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import yaml

MODELS = ("trinet", "resnet18", "resnet18_pretrained")


@dataclass(frozen=True)
class DataConfig:
    root: str = "/data/trivision"
    size: str = "128x96"

    def __post_init__(self) -> None:
        parse_size(self.size)  # raises ValueError if malformed


@dataclass(frozen=True)
class ModelConfig:
    name: str = "resnet18_pretrained"
    weights_dir: str = "~/.cache/trivision"
    freeze_epochs: int = 1

    def __post_init__(self) -> None:
        if self.name not in MODELS:
            raise ValueError(f"model.name must be one of {MODELS}, got {self.name!r}")
        if self.freeze_epochs < 0:
            raise ValueError(f"model.freeze_epochs must be >= 0, got {self.freeze_epochs}")


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 8
    batch_size: int = 32
    lr: float = 1e-3
    base_batch: int = 32
    scale_lr: str = "sqrt"
    backbone_lr_factor: float = 0.1
    weight_decay: float = 0.05
    warmup_epochs: int = 1
    label_smoothing: float = 0.1
    augment: bool = True
    amp: bool = False
    channels_last: bool = False
    num_workers: int = 0
    threads: int = 0

    def __post_init__(self) -> None:
        if self.epochs < 1 or self.batch_size < 1 or self.base_batch < 1:
            raise ValueError("train.epochs, train.batch_size and train.base_batch must be >= 1")
        if not 0 <= self.warmup_epochs < self.epochs:
            raise ValueError(f"train.warmup_epochs ({self.warmup_epochs}) must be in [0, "
                             f"train.epochs) = [0, {self.epochs}): for a run of one epoch, add "
                             "train.warmup_epochs=0")  # fmt: skip
        if self.scale_lr not in ("none", "linear", "sqrt"):
            raise ValueError(f"train.scale_lr must be none, linear or sqrt, got {self.scale_lr!r}")
        if self.lr <= 0 or self.backbone_lr_factor < 0 or self.weight_decay < 0:
            raise ValueError("train.lr must be > 0, backbone_lr_factor and weight_decay >= 0")
        if not 0 <= self.label_smoothing < 1:
            raise ValueError("train.label_smoothing must be in [0, 1)")


@dataclass(frozen=True)
class RunConfig:
    dir: str = "runs"
    name: str | None = None


@dataclass(frozen=True)
class TrackingConfig:
    experiment: str = "pj2-trivision"


@dataclass(frozen=True)
class Config:
    seed: int = 0
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    run: RunConfig = field(default_factory=RunConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def flat(self) -> dict[str, Any]:
        """{"train.lr": 0.001, …}: the parameters of an MLflow run."""
        out: dict[str, Any] = {}
        for key, value in self.to_dict().items():
            if isinstance(value, dict):
                out.update({f"{key}.{k}": v for k, v in value.items()})
            else:
                out[key] = value
        return out


SECTIONS = {
    "data": DataConfig,
    "model": ModelConfig,
    "train": TrainConfig,
    "run": RunConfig,
    "tracking": TrackingConfig,
}


def parse_size(text: str) -> tuple[int, int]:
    """'128x96' -> (128, 96): width, then height, like Pillow."""
    try:
        width, height = (int(v) for v in text.lower().split("x"))
    except ValueError:
        raise ValueError(f"a size is WIDTHxHEIGHT, like 128x96; got {text!r}") from None
    if width < 1 or height < 1:
        raise ValueError(f"a size must be positive, got {text!r}")
    return width, height


def _apply(raw: dict[str, Any], override: str) -> None:
    key, sep, value = override.partition("=")
    if not sep:
        raise ValueError(f"an override is key=value, like train.epochs=3; got {override!r}")
    parts = key.strip().split(".")
    target = raw
    for part in parts[:-1]:
        target = target.setdefault(part, {})
        if not isinstance(target, dict):
            raise ValueError(f"{key!r}: {part!r} is not a section")
    target[parts[-1]] = yaml.safe_load(value)


def _coerce(value: Any, kind: Any, name: str) -> Any:
    """YAML reads 3e-3 as a string and 128 as an int: give each field the type it declares."""
    try:
        if kind is float and isinstance(value, int | str) and not isinstance(value, bool):
            return float(value)
        if kind is int and isinstance(value, str):
            return int(value)
        number = isinstance(value, int | float) and not isinstance(value, bool)
        if kind in (str, str | None) and number:
            return str(value)
    except ValueError:
        raise ValueError(f"{name}: {value!r} is not a valid {kind.__name__}") from None
    if kind is bool and not isinstance(value, bool):
        raise ValueError(f"{name}: expected true or false, got {value!r}")
    return value


def _build(cls: type, values: dict[str, Any], where: str) -> Any:
    known = {f.name: f.type for f in fields(cls)}
    unknown = sorted(set(values) - set(known))
    if unknown:
        raise ValueError(f"unknown key(s) in {where}: {unknown}; known: {sorted(known)}")
    return cls(**{k: _coerce(v, known[k], f"{where}.{k}") for k, v in values.items()})


def load_config(path: Path = Path("conf/train.yaml"), overrides: list[str] | None = None) -> Config:
    """Read the YAML file, apply the overrides, check every value."""
    raw = yaml.safe_load(Path(path).read_text()) or {}
    for override in overrides or []:
        _apply(raw, override)
    sections = {name: _build(cls, raw.pop(name, {}) or {}, name) for name, cls in SECTIONS.items()}
    return _build(Config, {**raw, **sections}, "the configuration")


def with_overrides(cfg: Config, overrides: list[str]) -> Config:
    """A copy of ``cfg`` with more overrides (tests, notebooks)."""
    raw = cfg.to_dict()
    for override in overrides:
        _apply(raw, override)
    sections = {name: _build(cls, raw.pop(name), name) for name, cls in SECTIONS.items()}
    return replace(cfg, **raw, **sections)
