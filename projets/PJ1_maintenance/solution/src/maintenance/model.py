"""The model: a scikit-learn pipeline, a decision threshold chosen by cost, and its scores."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, make_scorer
from sklearn.model_selection import StratifiedKFold, TunedThresholdClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from maintenance.config import CostConfig, ModelConfig
from maintenance.features import add_features
from maintenance.schema import MACHINE_TYPES, RANGES

ENGINEERED = ["temperature_gap_k", "power_w", "strain_nm_min"]
NUMERIC = [*RANGES, *ENGINEERED]

# The types skops must trust to load the saved pipeline (P06 §1). Listed by the first failed
# save (or skops.io.get_untrusted_types), and checked one by one: add_features is our own
# function; _RemainderColsList is the list in which ColumnTransformer records the columns it
# leaves aside (here none: plain data); TreePredictor holds the trees of the gradient
# boosting (arrays of thresholds and leaf values). All come from our code or from the pinned
# scikit-learn, and none runs code when loaded; nothing else is accepted.
TRUSTED_TYPES = [
    "maintenance.features.add_features",
    "sklearn.compose._column_transformer._RemainderColsList",
    "sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor",
]


def build_pipeline(config: ModelConfig, seed: int) -> Pipeline:
    """Features, then encoding, then the classifier: the WHOLE chain is saved and served."""
    if config.kind == "hgb":
        classifier: Any = HistGradientBoostingClassifier(
            learning_rate=config.learning_rate,
            max_iter=config.max_iter,
            max_leaf_nodes=config.max_leaf_nodes,
            random_state=seed,
        )
    else:  # the baseline: a linear model, with balanced class weights
        classifier = LogisticRegression(max_iter=2000, class_weight="balanced")
    encode = ColumnTransformer(
        [
            ("type", OneHotEncoder(categories=[list(MACHINE_TYPES)]), ["type"]),
            ("numeric", StandardScaler(), NUMERIC),
        ]
    )
    return Pipeline(
        [("features", FunctionTransformer(add_features)), ("encode", encode), ("model", classifier)]
    )


def maintenance_cost(
    y_true: np.ndarray, y_pred: np.ndarray, missed_failure: float, needless_inspection: float
) -> float:
    """Total cost of the decisions: each missed failure and each needless inspection costs."""
    _, false_alarms, missed, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float(missed_failure * missed + needless_inspection * false_alarms)


def tune_threshold(
    pipeline: Pipeline, X: pd.DataFrame, y: np.ndarray, cost: CostConfig, *, folds: int, seed: int
) -> tuple[Pipeline, float, float]:
    """Fit the pipeline on (X, y) and choose the threshold that minimizes the cost.

    The threshold is chosen by cross-validation on the TRAINING data (workbookIA ch. 15,
    §15.14), never on the test set. Returns the pipeline refitted on all of X, the threshold,
    and the cross-validated cost (mean cost per validation fold at that threshold): the number
    used to COMPARE models, so that the test set is only used to evaluate (P05 §6).
    """
    scorer = make_scorer(
        maintenance_cost,
        greater_is_better=False,
        missed_failure=cost.missed_failure,
        needless_inspection=cost.needless_inspection,
    )
    tuned = TunedThresholdClassifierCV(
        pipeline,
        scoring=scorer,
        cv=StratifiedKFold(folds, shuffle=True, random_state=seed),
        random_state=seed,
    )
    tuned.fit(X, y)
    # best_score_ is the scorer's value: minus the cost (greater_is_better=False).
    return tuned.estimator_, float(tuned.best_threshold_), -float(tuned.best_score_)


def evaluate(
    model: Pipeline, threshold: float, X: pd.DataFrame, y: np.ndarray, cost: CostConfig
) -> dict[str, float]:
    """Scores of the model at this threshold: what goes into MLflow and into the README."""
    proba = model.predict_proba(X)[:, 1]
    decision = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, decision, labels=[0, 1]).ravel()
    return {
        "average_precision": float(average_precision_score(y, proba)),
        "recall": float(tp / (tp + fn)) if tp + fn else 0.0,
        "precision": float(tp / (tp + fp)) if tp + fp else 0.0,
        "cost": maintenance_cost(y, decision, cost.missed_failure, cost.needless_inspection),
        "missed_failures": float(fn),
        "needless_inspections": float(fp),
        "failures": float(tp + fn),
    }
