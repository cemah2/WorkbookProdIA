"""P05 lab, step F: rebuild a run of train.py from what MLflow recorded, and compare.

Usage:
    python reproduce.py RUN_ID
"""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import mlflow
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

# The lab's own modules: common first (it makes ../katas importable), then your katas.
# isort: off
from common import data_fingerprint, environment, git_info, load_data, split
from config import load_config  # your kata P05.8
# isort: on


def main(run_id: str) -> None:
    client = mlflow.MlflowClient(os.environ["MLFLOW_TRACKING_URI"])
    run = client.get_run(run_id)
    recorded = run.data.tags
    # 1. Same inputs? Compare what was recorded with what we have now.
    X, y = load_data()
    now = {"data_sha256": data_fingerprint(X, y), **git_info(), **environment()}
    for key, value in now.items():
        status = (
            "same" if recorded.get(key) == value else f"DIFFERENT (recorded {recorded.get(key)})"
        )
        print(f"{key:<16} {value[:16]:<16} {status}")
    # 2. Same configuration: the config.yaml artifact of the run.
    with tempfile.TemporaryDirectory() as tmp:  # nothing left behind in your working copy
        # download_artifacts returns the local path as a str: load_config expects a Path
        settings = load_config(Path(client.download_artifacts(run_id, "config.yaml", tmp)))
    # 3. Same computation, same score?
    X_train, _, y_train, _ = split(
        X, y, test_size=settings.data.test_size, seed=settings.seed, stratify=settings.data.stratify
    )
    model = RandomForestClassifier(
        n_estimators=settings.model.n_estimators,
        max_depth=settings.model.max_depth,
        min_samples_leaf=settings.model.min_samples_leaf,
        random_state=settings.seed,
        n_jobs=-1,
    )
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=settings.seed)
    score = float(np.mean(cross_val_score(model, X_train, y_train, cv=folds)))
    before = run.data.metrics["cv_accuracy"]
    verdict = "identical" if score == before else "DIFFERENT"
    print(f"cv_accuracy recorded {before:.6f}, recomputed {score:.6f}: {verdict}")


if __name__ == "__main__":
    main(sys.argv[1])
