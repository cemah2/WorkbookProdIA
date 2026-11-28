"""P05 · The objective of an Optuna search, with pruning (P05.10).

Complete make_objective in YOUR copy (mon_travail/P05_experiences/katas/search.py), then run:

    python -m pytest modules/P05_experiences/tests/test_search.py -q
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import optuna


def make_objective(
    X: np.ndarray, y: np.ndarray, *, n_folds: int = 5, cv_seed: int = 0
) -> Callable[[optuna.Trial], float]:
    """Return the function that Optuna maximises: the cross-validated accuracy of a forest.

    Parameters
    ----------
    X, y : arrays
        The training data (never the test set: P05 §6).
    n_folds : int
        Number of folds of the cross-validation.
    cv_seed : int
        Seed of the folds AND of the forests, so that two trials with the same
        hyperparameters get exactly the same score.

    Returns
    -------
    callable
        objective(trial) -> float, which:
        1. asks the trial for four hyperparameters, IN THIS ORDER (the sampler draws them
           in the order they are asked: another order gives another search), with exactly
           these names and ranges (keyword arguments: Optuna 5 refuses step= or log= given
           by position):
           - "n_estimators": an int from 50 to 300, step 50;
           - "max_depth": an int from 2 to 32, on a logarithmic scale (log=True);
           - "min_samples_leaf": an int from 1 to 10;
           - "max_features": a categorical choice among "sqrt" and "log2";
        2. builds sklearn.ensemble.RandomForestClassifier(**those, random_state=cv_seed,
           n_jobs=1);
        3. cross-validates it on folds given by StratifiedKFold(n_folds, shuffle=True,
           random_state=cv_seed): after fold k (k = 0, 1, ...), it reports the mean accuracy
           of the folds done so far with trial.report(mean, step=k), and stops early with
           `raise optuna.TrialPruned()` if trial.should_prune() says so;
        4. returns the mean accuracy over the n_folds folds.
    """
    raise NotImplementedError("P05.10")
