"""P05 · A training script whose score changes from one run to the next (P05.11, reference)."""

from __future__ import annotations

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


def train_and_score(df: pd.DataFrame, seed: int = 0) -> float:
    """Train a forest on every column of df except "label", return its test accuracy.

    Three sources of randomness are now fixed:
    - set(df.columns) iterated in an order that depends on the hash of the strings, which
      changes in every Python process (PYTHONHASHSEED): the columns, so the trees, changed;
      a list comprehension keeps the order of df.columns;
    - train_test_split without random_state: another split at each call;
    - RandomForestClassifier without random_state: other bootstrap samples and other
      feature draws at each call.
    """
    features = [c for c in df.columns if c != "label"]
    X = df[features].to_numpy()
    y = df["label"].to_numpy()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=seed
    )
    model = RandomForestClassifier(n_estimators=50, n_jobs=1, random_state=seed)
    model.fit(X_train, y_train)
    return float(model.score(X_test, y_test))
