"""P05 · The objective of an Optuna search, with pruning (P05.10, reference)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import optuna
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold


def make_objective(
    X: np.ndarray, y: np.ndarray, *, n_folds: int = 5, cv_seed: int = 0
) -> Callable[[optuna.Trial], float]:
    """Return the cross-validated accuracy of a forest, as an Optuna objective (see the stub)."""
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=cv_seed)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 50, 300, step=50),
            "max_depth": trial.suggest_int("max_depth", 2, 32, log=True),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2"]),
        }
        scores = []
        for k, (train_idx, val_idx) in enumerate(folds.split(X, y)):
            model = RandomForestClassifier(**params, random_state=cv_seed, n_jobs=1)
            model.fit(X[train_idx], y[train_idx])
            scores.append(model.score(X[val_idx], y[val_idx]))
            trial.report(float(np.mean(scores)), step=k)  # the running mean, after k + 1 folds
            if trial.should_prune():  # the pruner compares with the other trials at step k
                raise optuna.TrialPruned()
        return float(np.mean(scores))

    return objective
