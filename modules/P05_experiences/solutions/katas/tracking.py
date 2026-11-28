"""P05 · Record a training run in MLflow (P05.9, reference)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import mlflow
import mlflow.sklearn


def flatten_params(config: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten a nested configuration into "dotted.keys" (see the stub)."""
    flat: dict[str, Any] = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping):
            flat.update(flatten_params(value, prefix=name + "."))
        else:
            flat[name] = value
    return flat


def log_training_run(
    config: Mapping[str, Any],
    metrics: Mapping[str, float],
    model: Any,
    *,
    tracking_uri: str,
    experiment: str,
    run_name: str | None = None,
    tags: Mapping[str, str] | None = None,
    trusted_types: Sequence[str] = (),
) -> str:
    """Record one training run in MLflow, and return its run id (see the stub)."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment)
    # The `with` block ends the run, FINISHED or FAILED, whatever happens inside.
    with mlflow.start_run(run_name=run_name, tags=dict(tags or {})) as run:
        mlflow.log_params(flatten_params(config))
        mlflow.log_metrics(dict(metrics))
        mlflow.log_dict(dict(config), "config.yaml")
        mlflow.sklearn.log_model(model, name="model", skops_trusted_types=list(trusted_types))
        return run.info.run_id
