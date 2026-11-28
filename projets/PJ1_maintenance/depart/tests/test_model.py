"""Contract tests given with the kit: make them pass, then add YOUR tests (see GRILLE.md)."""

import numpy as np

from maintenance.config import CostConfig, ModelConfig
from maintenance.model import build_pipeline, evaluate, maintenance_cost, tune_threshold
from maintenance.schema import FEATURES, TARGET


def test_cost_counts_both_mistakes():
    y_true = np.array([1, 1, 0, 0, 0])
    y_pred = np.array([1, 0, 1, 1, 0])  # one missed failure, two needless inspections
    assert maintenance_cost(y_true, y_pred, missed_failure=10, needless_inspection=1) == 12


def test_threshold_is_tuned_and_the_model_learns(readings):
    train, test = readings.iloc[:450], readings.iloc[450:]
    cost = CostConfig()
    model, threshold, cv_cost = tune_threshold(
        build_pipeline(ModelConfig(max_iter=30), seed=0),
        train[FEATURES],
        train[TARGET].to_numpy(),
        cost,
        folds=3,
        seed=0,
    )
    assert 0 < threshold < 1
    assert cv_cost > 0  # a cost, not the scorer's negative value
    scores = evaluate(model, threshold, test[FEATURES], test[TARGET].to_numpy(), cost)
    never = maintenance_cost(test[TARGET], np.zeros(len(test)), 10, 1)  # never predict failure
    assert scores["cost"] < never / 2
    assert scores["recall"] > 0.5
