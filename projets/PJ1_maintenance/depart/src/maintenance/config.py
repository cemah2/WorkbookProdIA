"""The training configuration: conf/train.yaml, checked at start-up (P05 §4)."""

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class CostConfig:
    missed_failure: float = 10.0
    needless_inspection: float = 1.0

    def __post_init__(self) -> None:
        if not (self.missed_failure > 0 and self.needless_inspection > 0):
            raise ValueError("cost.missed_failure and cost.needless_inspection must be > 0")


@dataclass(frozen=True)
class ModelConfig:
    kind: str = "hgb"
    learning_rate: float = 0.1
    max_iter: int = 100
    max_leaf_nodes: int = 31

    def __post_init__(self) -> None:
        if self.kind not in ("hgb", "logreg"):
            raise ValueError(f"model.kind must be 'hgb' or 'logreg', got {self.kind!r}")


@dataclass(frozen=True)
class TrainConfig:
    seed: int = 0
    test_size: float = 0.2
    cv_folds: int = 5
    cost: CostConfig = CostConfig()
    model: ModelConfig = ModelConfig()
    min_recall: float = 0.8
    experiment: str = "pj1-maintenance"
    registered_model: str = "pj1-maintenance"

    def __post_init__(self) -> None:
        if not 0 < self.test_size < 1:
            raise ValueError(f"test_size must be in (0, 1), got {self.test_size}")
        if self.cv_folds < 2:
            raise ValueError(f"cv_folds must be >= 2, got {self.cv_folds}")


def load_config(path: Path = Path("conf/train.yaml"), **overrides: object) -> TrainConfig:
    """Read the YAML file; keyword overrides (from the command line) win, e.g. kind="logreg"."""
    raw = yaml.safe_load(path.read_text()) or {}
    model = {**raw.get("model", {}), **{k: v for k, v in overrides.items() if k == "kind"}}
    return TrainConfig(
        seed=raw.get("seed", 0),
        test_size=raw.get("test_size", 0.2),
        cv_folds=raw.get("cv_folds", 5),
        cost=CostConfig(**raw.get("cost", {})),
        model=ModelConfig(**model),
        min_recall=raw.get("promotion", {}).get("min_recall", 0.8),
        experiment=raw.get("mlflow", {}).get("experiment", "pj1-maintenance"),
        registered_model=raw.get("mlflow", {}).get("registered_model", "pj1-maintenance"),
    )
