"""P05 lab, step D: one training run, configured by Hydra, recorded in MLflow.

Usage (the tunnel to MLflow open, MLFLOW_TRACKING_URI set):
    python train.py                                  # the configuration of conf/
    python train.py model.n_estimators=300 seed=1    # overrides
    python train.py model=forest_fast                # another file of the group "model"
    python train.py -m model.n_estimators=50,100,200 # a sweep: one run per value
"""

from __future__ import annotations

import os
from dataclasses import asdict

import hydra
import numpy as np
from omegaconf import DictConfig
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

# The lab's own modules: common first (it makes ../katas importable), then your katas.
# isort: off
from common import TRUSTED_TYPES, data_fingerprint, environment, git_info, load_data, split
from config import DataConfig, ModelConfig, TrainConfig  # your kata P05.8
from seeds import seed_everything  # your kata P05.7
from tracking import log_training_run  # your kata P05.9
# isort: on


@hydra.main(version_base="1.3", config_path="conf", config_name="config")
def main(cfg: DictConfig) -> float:
    # Hydra composed the configuration; the dataclasses of P05.8 validate it.
    settings = TrainConfig(
        seed=cfg.seed, data=DataConfig(**cfg.data), model=ModelConfig(**cfg.model)
    )
    seed_everything(settings.seed)
    X, y = load_data()
    X_train, X_test, y_train, y_test = split(
        X, y, test_size=settings.data.test_size, seed=settings.seed, stratify=settings.data.stratify
    )
    model = RandomForestClassifier(**asdict(settings.model), random_state=settings.seed, n_jobs=-1)
    # Score on the training data only (5-fold cross-validation): the test set stays untouched.
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=settings.seed)
    scores = cross_val_score(model, X_train, y_train, cv=folds)
    model.fit(X_train, y_train)
    metrics = {"cv_accuracy": float(np.mean(scores)), "cv_accuracy_std": float(np.std(scores))}
    tags = {"data_sha256": data_fingerprint(X, y), **git_info(), **environment()}
    run_id = log_training_run(
        asdict(settings),
        metrics,
        model,
        tracking_uri=os.environ["MLFLOW_TRACKING_URI"],
        experiment=cfg.experiment,
        run_name=f"forest-{settings.model.n_estimators}-seed{settings.seed}",
        tags=tags,
        trusted_types=TRUSTED_TYPES,
    )
    print(
        f"run {run_id}: cv_accuracy {metrics['cv_accuracy']:.4f} ± {metrics['cv_accuracy_std']:.4f}"
    )
    return metrics["cv_accuracy"]


if __name__ == "__main__":
    main()
