"""Tests of P05.10 (modules/P05_experiences/katas/search.py): an Optuna objective.

Oracle: scikit-learn's own cross-validation, with the same folds and the same seeds."""

import numpy as np
import pytest
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold

optuna = pytest.importorskip(
    "optuna", reason="Optuna nécessaire (uv pip install -r requirements.txt)"
)
optuna.logging.set_verbosity(optuna.logging.WARNING)

from optuna.distributions import CategoricalDistribution, IntDistribution  # noqa: E402

PARAMS = {"n_estimators": 50, "max_depth": 4, "min_samples_leaf": 2, "max_features": "sqrt"}


@pytest.fixture(scope="module")
def data():
    X, y = load_digits(return_X_y=True)
    return X[:240], y[:240]


def fold_scores(X, y, params, n_folds, seed):
    folds = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    scores = []
    for train_idx, val_idx in folds.split(X, y):
        model = RandomForestClassifier(**params, random_state=seed, n_jobs=1)
        scores.append(model.fit(X[train_idx], y[train_idx]).score(X[val_idx], y[val_idx]))
    return scores


def test_value_is_the_cross_validated_accuracy(kata, data):
    X, y = data
    objective = kata("search").make_objective(X, y, n_folds=3, cv_seed=1)
    got = objective(optuna.trial.FixedTrial(PARAMS))
    expected = float(np.mean(fold_scores(X, y, PARAMS, 3, 1)))
    if not np.isclose(got, expected):
        pytest.fail(
            f"valeur de l'objectif : attendu {expected:.4f} (accuracy moyenne sur 3 folds), "
            f"obtenu {got}",
            pytrace=False,
        )


def test_search_space(kata, data):
    X, y = data
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.RandomSampler(seed=0))
    study.optimize(kata("search").make_objective(X, y, n_folds=2), n_trials=2)
    expected = {
        "n_estimators": IntDistribution(50, 300, step=50),
        "max_depth": IntDistribution(2, 32, log=True),
        "min_samples_leaf": IntDistribution(1, 10),
        "max_features": CategoricalDistribution(("sqrt", "log2")),
    }
    got = study.trials[0].distributions
    if got != expected:
        wrong = {k: (expected.get(k), got.get(k)) for k in set(expected) | set(got)}
        wrong = {k: v for k, v in wrong.items() if v[0] != v[1]}
        pytest.fail(
            f"espace de recherche : attendu les quatre distributions du contrat, obtenu des écarts "
            f"(attendu, obtenu) : {wrong}",
            pytrace=False,
        )


def test_hyperparameters_asked_in_order(kata, data):
    X, y = data
    trial = optuna.trial.FixedTrial(PARAMS)
    kata("search").make_objective(X, y, n_folds=2)(trial)
    expected = list(PARAMS)
    got = list(trial.params)
    if got != expected:
        pytest.fail(
            f"ordre des demandes au trial : attendu {expected}, obtenu {got}",
            pytrace=False,
        )


def test_reports_the_running_mean(kata, data):
    X, y = data
    study = optuna.create_study(direction="maximize", pruner=optuna.pruners.NopPruner())
    study.enqueue_trial(PARAMS)
    study.optimize(kata("search").make_objective(X, y, n_folds=3, cv_seed=0), n_trials=1)
    scores = fold_scores(X, y, PARAMS, 3, 0)
    expected = {k: float(np.mean(scores[: k + 1])) for k in range(3)}
    got = study.trials[0].intermediate_values
    if sorted(got) != [0, 1, 2] or not all(np.isclose(got[k], expected[k]) for k in expected):
        pytest.fail(
            f"valeurs rapportées (trial.report) : attendu "
            f"{ {k: round(v, 4) for k, v in expected.items()} }, obtenu "
            f"{ {k: round(v, 4) for k, v in got.items()} }",
            pytrace=False,
        )


class AlwaysPrune(optuna.pruners.BasePruner):
    """A pruner that stops every trial at its first report."""

    def prune(self, study, trial):
        return True


def test_a_pruned_trial_stops_early(kata, data):
    X, y = data
    study = optuna.create_study(direction="maximize", pruner=AlwaysPrune())
    study.enqueue_trial(PARAMS)
    study.optimize(kata("search").make_objective(X, y, n_folds=3), n_trials=1)
    trial = study.trials[0]
    if trial.state != optuna.trial.TrialState.PRUNED or sorted(trial.intermediate_values) != [0]:
        pytest.fail(
            "élagage : attendu un trial PRUNED après le premier fold (un seul report), obtenu "
            f"{trial.state.name} avec les reports {sorted(trial.intermediate_values)}",
            pytrace=False,
        )
