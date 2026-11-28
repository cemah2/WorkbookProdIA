"""Tests of P05.7 (modules/P05_experiences/katas/seeds.py): seed_everything.

Oracles: fresh generators of the standard library and of NumPy, created with the same seed."""

import os
import random
import subprocess
import sys
import types

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def restore_hashseed(monkeypatch):
    """seed_everything writes os.environ: give the variable back its value after each test."""
    monkeypatch.setenv("PYTHONHASHSEED", "0")


def test_python_and_numpy_global_generators(kata):
    kata("seeds").seed_everything(42)
    got_py = [random.random() for _ in range(3)]
    got_np = np.random.rand(3).tolist()
    ref_py = random.Random(42)
    expected_py = [ref_py.random() for _ in range(3)]
    expected_np = np.random.RandomState(42).rand(3).tolist()
    if got_py != expected_py:
        pytest.fail(
            f"random après seed_everything(42) : attendu {expected_py[0]:.6f}…, "
            f"obtenu {got_py[0]:.6f}…",
            pytrace=False,
        )
    if got_np != expected_np:
        pytest.fail(
            f"np.random.rand après seed_everything(42) : attendu {expected_np[0]:.6f}…, "
            f"obtenu {got_np[0]:.6f}…",
            pytrace=False,
        )


def test_returns_a_seeded_generator(kata):
    rng = kata("seeds").seed_everything(7)
    if not isinstance(rng, np.random.Generator):
        pytest.fail(
            f"valeur renvoyée : attendu un np.random.Generator, obtenu {type(rng).__name__}",
            pytrace=False,
        )
    got = rng.integers(0, 1000, 5).tolist()
    expected = np.random.default_rng(7).integers(0, 1000, 5).tolist()
    if got != expected:
        pytest.fail(f"tirages du générateur : attendu {expected}, obtenu {got}", pytrace=False)


def test_child_processes_inherit_the_hash_seed(kata):
    kata("seeds").seed_everything(123)
    if os.environ.get("PYTHONHASHSEED") != "123":
        pytest.fail(
            f"PYTHONHASHSEED : attendu '123', obtenu {os.environ.get('PYTHONHASHSEED')!r}",
            pytrace=False,
        )
    code = "print(list({'line_id', 'class_id', 'confidence', 'latency_ms', 'weight_g'}))"
    runs = [
        subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=False
        ).stdout
        for _ in range(2)
    ]
    if runs[0] != runs[1]:
        pytest.fail(
            f"ordre d'un set dans deux processus enfants : attendu le même, obtenu {runs}",
            pytrace=False,
        )


def test_torch_is_seeded_when_installed(kata, monkeypatch):
    calls = []
    fake = types.ModuleType("torch")
    fake.manual_seed = calls.append
    monkeypatch.setitem(sys.modules, "torch", fake)  # a fake PyTorch, to see the call
    kata("seeds").seed_everything(5)
    if calls != [5]:
        pytest.fail(f"torch.manual_seed : attendu un appel avec 5, obtenu {calls}", pytrace=False)


def test_works_without_torch(kata, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # `import torch` now raises ImportError
    try:
        kata("seeds").seed_everything(5)
    except ImportError as exc:
        pytest.fail(f"sans PyTorch : attendu aucune erreur, obtenu {exc!r}", pytrace=False)


@pytest.mark.parametrize(
    ("seed", "error"),
    [(3.5, TypeError), ("42", TypeError), (True, TypeError), (-1, ValueError), (2**32, ValueError)],
    ids=["float", "str", "bool", "negative", "too-big"],
)
def test_invalid_seeds(kata, expect_error, seed, error):
    expect_error(error, lambda: kata("seeds").seed_everything(seed), f"seed_everything({seed!r})")
