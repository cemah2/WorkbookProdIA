"""Tests of P05.11 (modules/P05_experiences/katas/unstable.py): a non-deterministic score.

The function must give the same accuracy for the same data and seed, in this process and in
two other Python processes started with different hash seeds."""

import json
import subprocess
import sys

import pandas as pd
import pytest
from sklearn.datasets import load_digits

RUNNER = """
import importlib.util, json, sys
import pandas as pd
from sklearn.datasets import load_digits
spec = importlib.util.spec_from_file_location("unstable_kata", sys.argv[1])
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
X, y = load_digits(return_X_y=True)
df = pd.DataFrame(X, columns=[f"px_{i:02d}" for i in range(X.shape[1])]).assign(label=y)
print(json.dumps([module.train_and_score(df, seed=0) for _ in range(2)]))
"""


@pytest.fixture(scope="module")
def digits():
    X, y = load_digits(return_X_y=True)
    return pd.DataFrame(X, columns=[f"px_{i:02d}" for i in range(X.shape[1])]).assign(label=y)


def test_same_score_every_time(kata, digits):
    m = kata("unstable")
    scores = [m.train_and_score(digits, seed=0) for _ in range(4)]
    if len(set(scores)) > 1:
        pytest.fail(
            "quatre appels avec seed=0 : attendu quatre fois le même score, obtenu "
            f"{[round(x, 4) for x in scores]}",
            pytrace=False,
        )


def test_each_seed_gives_its_own_score(kata, digits):
    m = kata("unstable")
    scores = {}
    for seed in (0, 1, 2):
        first, second = m.train_and_score(digits, seed=seed), m.train_and_score(digits, seed=seed)
        if first != second:
            pytest.fail(
                f"deux appels avec seed={seed} : attendu le même score, obtenu "
                f"{first:.4f} puis {second:.4f}",
                pytrace=False,
            )
        scores[seed] = first
    if len(set(scores.values())) == 1:
        pytest.fail(
            "graines 0, 1 et 2 : attendu des découpages différents (des scores différents), "
            f"obtenu trois fois {scores[0]:.4f}",
            pytrace=False,
        )


def test_features_follow_the_column_order(kata, digits):
    m = kata("unstable")
    renamed = digits.rename(columns={f"px_{i:02d}": f"px_{63 - i:02d}" for i in range(64)})
    scores = [m.train_and_score(df, seed=0) for df in (digits, digits, renamed, renamed)]
    if len(set(scores)) > 1:
        pytest.fail(
            "mêmes colonnes dans le même ordre, seuls les noms changent : attendu quatre fois le "
            f"même score, obtenu {[round(x, 4) for x in scores]}",
            pytrace=False,
        )


def test_same_score_in_other_processes(kata, monkeypatch):
    path = kata("unstable").__file__
    scores = []
    for hash_seed in ("1", "2"):
        monkeypatch.setenv("PYTHONHASHSEED", hash_seed)
        done = subprocess.run(
            [sys.executable, "-c", RUNNER, path],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if done.returncode != 0:
            last = (done.stderr.strip().splitlines() or ["?"])[-1]
            pytest.fail(
                f"processus PYTHONHASHSEED={hash_seed} : attendu un score, obtenu {last}",
                pytrace=False,
            )
        scores.extend(json.loads(done.stdout))
    if len(set(scores)) > 1:
        pytest.fail(
            "deux processus Python (PYTHONHASHSEED=1 et 2), deux appels chacun, seed=0 : attendu "
            f"quatre fois le même score, obtenu {[round(x, 4) for x in scores]}",
            pytrace=False,
        )
