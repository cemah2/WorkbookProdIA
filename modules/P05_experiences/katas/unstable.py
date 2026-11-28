"""P05 · A training script whose score changes from one run to the next (P05.11).

The score of train_and_score should depend only on the data and on `seed`. It does not:
run it twice, or in two Python processes, and the accuracy changes. Fix YOUR copy
(mon_travail/P05_experiences/katas/unstable.py), then run:

    python -m pytest modules/P05_experiences/tests/test_unstable.py -q
"""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def train_and_score(df: pd.DataFrame, seed: int = 0) -> float:
    """Train a forest on every column of df except "label", return its test accuracy.

    Contract: for the same df and the same seed, the same accuracy, in any process; another
    seed gives another split and another forest (and in general another accuracy). The
    features are used in the order of the columns of df.
    """
    features = list(set(df.columns) - {"label"})
    X = df[features].to_numpy()
    y = df["label"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y)
    model = RandomForestClassifier(n_estimators=50, n_jobs=1)
    model.fit(X_train, y_train)
    return float(model.score(X_test, y_test))
