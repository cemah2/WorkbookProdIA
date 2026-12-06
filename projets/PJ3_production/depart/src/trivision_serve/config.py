"""Read conf/budget.yaml: the release budget of a model, and the objectives of the service."""

from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any

import yaml

BUDGET_FILE = Path("conf/budget.yaml")  # commands run from the root of the repository


@dataclass(frozen=True)
class ModelBudget:
    """What a candidate model must meet to ship (section ``model`` of conf/budget.yaml)."""

    threads: int
    p99_ms: float
    min_accuracy: float
    max_accuracy_drop: float
    min_agreement: float
    max_rss_mb: float


@dataclass(frozen=True)
class ServiceObjectives:
    """The SLOs of the API (section ``service`` of conf/budget.yaml)."""

    period_days: float
    availability: float
    latency_ms: float
    latency_target: float


def _section(path: Path, name: str, kind: type) -> Any:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    section = data.get(name) or {}
    values = {}
    for field in fields(kind):
        value = section.get(field.name)
        if value is None:
            raise ValueError(
                f"{path}: {name}.{field.name} is missing or null: write your value first "
                "(J1 for the model budget, J6 for the service objectives)"
            )
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise ValueError(f"{path}: {name}.{field.name} must be a number, got {value!r}")
        if value <= 0:
            raise ValueError(f"{path}: {name}.{field.name} must be positive, got {value}")
        values[field.name] = int(value) if field.type is int else float(value)
    return kind(**values)


def load_budget(path: Path = BUDGET_FILE) -> ModelBudget:
    """The ``model`` section, checked: every value set and positive; shares at most 1."""
    budget = _section(path, "model", ModelBudget)
    for name in ("min_accuracy", "max_accuracy_drop", "min_agreement"):
        if getattr(budget, name) > 1:
            raise ValueError(f"{path}: model.{name} is a share, at most 1")
    return budget


def load_objectives(path: Path = BUDGET_FILE) -> ServiceObjectives:
    """The ``service`` section, checked: the two objectives are shares strictly below 1."""
    objectives = _section(path, "service", ServiceObjectives)
    for name in ("availability", "latency_target"):
        if getattr(objectives, name) >= 1:
            raise ValueError(f"{path}: service.{name} must be below 1 (1 leaves no error budget)")
    return objectives
