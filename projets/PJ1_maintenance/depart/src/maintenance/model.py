"""The model: a scikit-learn pipeline, a decision threshold chosen by cost, and its scores."""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from maintenance.config import CostConfig, ModelConfig

# TODO (J2): the types skops must trust to load the saved pipeline (P06 §1). The first
# `train --local` prints the scores, then its save fails with the list of the types skops does
# not know ("references untrusted types [...]"). Review each one before adding it here:
# - where does it come from? maintenance.* is your code; sklearn.* is the pinned
#   scikit-learn; anything else (builtins, os, subprocess, a module you do not know) is
#   refused;
# - what is it? a function you wrote, or a class that only holds data (arrays, a list of
#   column names), runs no code of its own when loaded: it can be trusted. Look the name up in
#   the scikit-learn source or documentation if needed, and note your verdict in a comment.
TRUSTED_TYPES: list[str] = []


def build_pipeline(config: ModelConfig, seed: int) -> Pipeline:
    """The WHOLE chain that will be saved and served (workbookIA ch. 15, §15.9.5 and §15.13).

    Steps, in this order:
    1. "features": FunctionTransformer(add_features). A FunctionTransformer turns a plain
       function into a pipeline step (its transform calls the function); this is why the saved
       model contains a reference to add_features, which skops must trust;
    2. "encode": a ColumnTransformer that one-hot encodes "type" (categories fixed to
       MACHINE_TYPES, so that a batch without H still has three columns) and standardizes
       the numeric columns (the five sensors and the three engineered features);
    3. "model": HistGradientBoostingClassifier(learning_rate, max_iter, max_leaf_nodes,
       random_state=seed) if config.kind == "hgb", else the baseline
       LogisticRegression(max_iter=2000, class_weight="balanced").
    """
    raise NotImplementedError("PJ1 J2: build_pipeline")


def maintenance_cost(
    y_true: np.ndarray, y_pred: np.ndarray, missed_failure: float, needless_inspection: float
) -> float:
    """Total cost of the decisions (labels 0/1).

    cost = missed_failure x (false negatives) + needless_inspection x (false positives).
    Example: y_true = [1, 1, 0, 0, 0], y_pred = [1, 0, 1, 1, 0], costs 10 and 1 -> 12.0.
    """
    raise NotImplementedError("PJ1 J2: maintenance_cost")


def tune_threshold(
    pipeline: Pipeline, X: pd.DataFrame, y: np.ndarray, cost: CostConfig, *, folds: int, seed: int
) -> tuple[Pipeline, float, float]:
    """Fit the pipeline on (X, y) and choose the threshold that MINIMIZES the cost.

    Use TunedThresholdClassifierCV (workbookIA ch. 15, §15.14 and exercise 15.25) with
    cv=StratifiedKFold(folds, shuffle=True, random_state=seed), random_state=seed, and a
    scorer built from maintenance_cost:
        make_scorer(maintenance_cost, greater_is_better=False,
                    missed_failure=..., needless_inspection=...)
    make_scorer turns a metric function (y_true, y_pred) into a scorer; the extra keyword
    arguments are passed to the function at each call; greater_is_better=False says that a
    cost must be MINIMIZED (the scorer returns minus the cost, so that "bigger is better"
    still holds for scikit-learn).
    Return three values: the pipeline refitted on all of X (attribute
    estimator_), the threshold (best_threshold_), and the cross-validated cost, a POSITIVE
    number: minus best_score_. This cost compares models (promote.py); the test set only
    evaluates them.
    """
    raise NotImplementedError("PJ1 J2: tune_threshold")


def evaluate(
    model: Pipeline, threshold: float, X: pd.DataFrame, y: np.ndarray, cost: CostConfig
) -> dict[str, float]:
    """Scores of the model at this threshold (decision: score >= threshold).

    Keys (all floats): average_precision (computed on the scores, not the decisions),
    recall, precision (0.0 when undefined), cost, missed_failures, needless_inspections,
    failures (the number of real failures in y).
    """
    raise NotImplementedError("PJ1 J2: evaluate")
