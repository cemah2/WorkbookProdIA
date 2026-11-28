import numpy as np
import pytest

from maintenance.config import CostConfig, ModelConfig, load_config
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


def test_baseline_pipeline_also_fits(readings):
    pipeline = build_pipeline(ModelConfig(kind="logreg"), seed=0)
    pipeline.fit(readings[FEATURES], readings[TARGET])
    assert pipeline.predict_proba(readings[FEATURES].head(3)).shape == (3, 2)


def test_config_is_checked(tmp_path):
    path = tmp_path / "train.yaml"
    path.write_text("test_size: 0.2\nmodel:\n  kind: hgb\n")
    assert load_config(path, kind="logreg").model.kind == "logreg"
    path.write_text("test_size: 1.5\n")
    with pytest.raises(ValueError, match="test_size"):
        load_config(path)
    path.write_text("model:\n  kind: forest\n")
    with pytest.raises(ValueError, match="kind"):
        load_config(path)
