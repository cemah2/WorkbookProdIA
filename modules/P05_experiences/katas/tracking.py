"""P05 · Record a training run in MLflow (P05.9).

Complete flatten_params and log_training_run in YOUR copy
(mon_travail/P05_experiences/katas/tracking.py), then run:

    python -m pytest modules/P05_experiences/tests/test_tracking.py -q

The tests use a local MLflow store (an SQLite file in a temporary folder): no server needed.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def flatten_params(config: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten a nested configuration into "dotted.keys", the way MLflow parameters are named.

    Parameters
    ----------
    config : mapping
        A configuration, possibly nested: {"seed": 0, "model": {"n_estimators": 100}}.
    prefix : str
        Prepended to every key (used by the recursive calls).

    Returns
    -------
    dict
        One entry per leaf, values unchanged (None stays None; a list stays a list):
        {"seed": 0, "model.n_estimators": 100}. An empty sub-dict produces no entry.
    """
    raise NotImplementedError("P05.9")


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
    """Record one training run in MLflow, and return its run id.

    Steps, in this order:
    1. point MLflow at tracking_uri (mlflow.set_tracking_uri) and select the experiment
       (mlflow.set_experiment creates it if needed);
    2. open a run named run_name, with the given tags, in a `with mlflow.start_run(...)`
       block: if anything fails inside, the block ends the run with the status FAILED and
       lets the exception through (no run is left open);
    3. inside the run: log the flattened configuration as parameters (flatten_params), the
       metrics, the configuration itself as the artifact "config.yaml" (mlflow.log_dict),
       and the model under the name "model" with mlflow.sklearn.log_model, passing
       skops_trusted_types=list(trusted_types) (MLflow saves scikit-learn models with skops,
       which refuses types it does not know: P05 §5).

    Parameters
    ----------
    config : mapping
        The configuration of the run (nested dicts).
    metrics : mapping
        Final metrics, e.g. {"test_accuracy": 0.97}.
    model : a fitted scikit-learn estimator
    tracking_uri : str
        "http://127.0.0.1:5001" for the server of the lab, "sqlite:///path/mlflow.db" for a
        local store.
    experiment : str
        The name of the experiment.
    run_name, tags : optional
        The name of the run, and tags such as {"git_commit": "1a2b3c4"}.
    trusted_types : sequence of str
        Types that skops must accept, e.g. ["sklearn.tree._tree.Tree"] for a random forest.

    Returns
    -------
    str
        The id of the run (run.info.run_id).
    """
    raise NotImplementedError("P05.9")
