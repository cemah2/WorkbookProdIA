"""P05 lab, step C: how much does the score move with the seed alone? (P05.12)

Usage:
    python seed_spread.py
Twenty forests that differ only by their seed (same split), then twenty splits that differ
only by their seed (same forest seed). Nothing else changes.
"""

from __future__ import annotations

import time

import numpy as np
from sklearn.ensemble import RandomForestClassifier

# The lab's own modules: common first (it makes ../katas importable), then your katas.
# isort: off
from common import load_data, split
# isort: on


def accuracy(X, y, *, split_seed: int, model_seed: int) -> float:
    X_train, X_test, y_train, y_test = split(X, y, test_size=0.25, seed=split_seed)
    model = RandomForestClassifier(n_estimators=100, random_state=model_seed, n_jobs=-1)
    return float(model.fit(X_train, y_train).score(X_test, y_test))


def describe(name: str, scores: list[float]) -> None:
    a = np.array(scores)
    gap = 100 * (a.max() - a.min())
    print(
        f"{name:<17} min {a.min():.4f}  max {a.max():.4f}  "
        f"gap {gap:.2f} pts  std {100 * a.std(ddof=1):.2f} pts"
    )


def main() -> None:
    X, y = load_data()
    start = time.perf_counter()
    describe("model seed only", [accuracy(X, y, split_seed=0, model_seed=s) for s in range(20)])
    describe("split seed only", [accuracy(X, y, split_seed=s, model_seed=0) for s in range(20)])
    print(f"({time.perf_counter() - start:.1f} s)")


if __name__ == "__main__":
    main()
