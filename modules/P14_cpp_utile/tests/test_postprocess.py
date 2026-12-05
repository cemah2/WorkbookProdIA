"""Tests of the kata P14.5: softmax and top_k in katas/postprocess.cpp (C++ and pybind11).

The tests compile YOUR file into a Python module named postprocess (a few seconds the first
time) and compare it with NumPy and SciPy. A compiler error is shown as the test failure.
"""

import numpy as np
import pytest
from scipy.special import softmax as scipy_softmax


@pytest.fixture
def post(cpp_kata):
    return cpp_kata("postprocess.cpp", "P14.5")


def logits(n: int = 5, c: int = 6, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).normal(0.0, 3.0, (n, c)).astype(np.float32)


# --- softmax -----------------------------------------------------------------------------


def test_softmax_matches_scipy(post):
    x = logits()
    got = post.softmax(x)
    assert isinstance(got, np.ndarray), f"attendu un tableau NumPy, obtenu {type(got).__name__}"
    assert got.shape == x.shape, f"attendu la forme {x.shape}, obtenu {got.shape}"
    assert got.dtype == np.float32, f"attendu float32, obtenu {got.dtype}"
    expected = scipy_softmax(x.astype(np.float64), axis=1)
    gap = float(np.abs(got - expected).max())
    assert gap < 1e-6, f"attendu les probabilités de SciPy à 1e-6 près, obtenu un écart {gap:.2e}"


def test_softmax_rows_sum_to_one(post):
    sums = post.softmax(logits(8, 6, seed=1)).sum(axis=1)
    assert np.allclose(sums, 1.0, atol=1e-6), f"attendu des lignes de somme 1, obtenu {sums}"


def test_softmax_is_stable_with_large_logits(post):
    x = np.array([[1000.0, 1001.0, 999.0], [-1000.0, -1001.0, -999.0]], dtype=np.float32)
    got = post.softmax(x)
    assert np.isfinite(got).all(), (
        f"logits de ±1000 : attendu des probabilités finies, obtenu {got.tolist()} "
        "(exp(1000) déborde du float32)"
    )
    expected = scipy_softmax(x.astype(np.float64), axis=1)
    assert np.allclose(got, expected, atol=1e-6), (
        f"attendu {np.round(expected, 4).tolist()}, obtenu {np.round(got, 4).tolist()}"
    )


def test_softmax_accepts_float64_and_views(post):
    x = logits(4, 12, seed=2)
    view = x.astype(np.float64)[:, ::2]  # float64, and not contiguous
    got = post.softmax(view)
    expected = scipy_softmax(view, axis=1)
    assert got.shape == view.shape and np.allclose(got, expected, atol=1e-6), (
        "vue float64 non contiguë : attendu les probabilités de SciPy, obtenu "
        f"une forme {got.shape} ou des valeurs différentes"
    )


def test_softmax_leaves_its_input_alone(post):
    x = logits(3, 6, seed=3)
    before = x.copy()
    post.softmax(x)
    assert np.array_equal(x, before), "attendu des logits inchangés, obtenu des logits modifiés"


def test_softmax_of_zero_rows(post):
    got = post.softmax(np.zeros((0, 6), dtype=np.float32))
    assert got.shape == (0, 6), f"0 ligne : attendu la forme (0, 6), obtenu {got.shape}"


@pytest.mark.parametrize(
    ("array", "case"),
    [
        (np.zeros(6, dtype=np.float32), "un tableau à 1 dimension"),
        (np.zeros((2, 3, 4), dtype=np.float32), "un tableau à 3 dimensions"),
        (np.zeros((2, 0), dtype=np.float32), "un tableau sans colonne"),
    ],
    ids=["1-dim", "3-dims", "no-column"],
)
def test_softmax_rejects_bad_shapes(post, expect_error, array, case):
    expect_error(ValueError, lambda: post.softmax(array), f"softmax avec {case}")


# --- top_k -------------------------------------------------------------------------------


def numpy_top_k(x: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-x, axis=1, kind="stable")[:, :k]
    return order, np.take_along_axis(x, order, axis=1)


@pytest.mark.parametrize("k", [1, 3, 6])
def test_top_k_matches_numpy(post, k):
    x = logits(7, 6, seed=4)
    result = post.top_k(x, k=k)
    assert isinstance(result, tuple) and len(result) == 2, (
        f"attendu un tuple (indices, valeurs), obtenu {type(result).__name__}"
    )
    indices, values = result
    expected_indices, expected_values = numpy_top_k(x, k)
    assert indices.dtype == np.int64 and values.dtype == np.float32, (
        f"attendu des indices int64 et des valeurs float32, obtenu {indices.dtype} et "
        f"{values.dtype}"
    )
    assert indices.shape == (7, k), f"attendu des indices de forme (7, {k}), obtenu {indices.shape}"
    assert np.array_equal(indices, expected_indices), (
        f"k={k} : attendu les indices {expected_indices[0].tolist()} pour la première ligne, "
        f"obtenu {indices[0].tolist()}"
    )
    assert np.array_equal(values, expected_values), (
        f"k={k} : attendu les valeurs {expected_values[0].tolist()} pour la première ligne, "
        f"obtenu {values[0].tolist()}"
    )


def test_top_k_breaks_ties_by_smaller_index(post):
    x = np.array([[0.5, 2.0, 2.0, 1.0, 2.0]], dtype=np.float32)
    indices, _ = post.top_k(x, k=3)
    assert indices[0].tolist() == [1, 2, 4], (
        f"trois valeurs égales à 2.0 aux colonnes 1, 2 et 4 : attendu [1, 2, 4], "
        f"obtenu {indices[0].tolist()}"
    )


def test_top_k_accepts_float64_views_and_zero_rows(post):
    x = logits(4, 12, seed=6).astype(np.float64)[:, ::2]  # float64, and not contiguous
    indices, values = post.top_k(x, k=2)
    expected_indices, expected_values = numpy_top_k(x.astype(np.float32), 2)
    assert np.array_equal(indices, expected_indices) and np.allclose(values, expected_values), (
        f"vue float64 non contiguë : attendu les indices {expected_indices.tolist()}, "
        f"obtenu {indices.tolist()}"
    )
    indices, values = post.top_k(np.zeros((0, 6), dtype=np.float32), k=2)
    assert indices.shape == (0, 2) and values.shape == (0, 2), (
        f"0 ligne : attendu des formes (0, 2), obtenu {indices.shape} et {values.shape}"
    )


def test_top_k_takes_named_arguments(post):
    x = logits(2, 6, seed=5)
    indices, _ = post.top_k(scores=x, k=2)
    assert indices.shape == (2, 2), f"attendu la forme (2, 2), obtenu {indices.shape}"


@pytest.mark.parametrize(
    ("array", "k", "case"),
    [
        (np.zeros((2, 6), dtype=np.float32), 0, "k = 0"),
        (np.zeros((2, 6), dtype=np.float32), 7, "k = 7 pour 6 colonnes"),
        (np.zeros(6, dtype=np.float32), 1, "un tableau à 1 dimension"),
    ],
    ids=["k-0", "k-too-large", "1-dim"],
)
def test_top_k_rejects_bad_arguments(post, expect_error, array, k, case):
    expect_error(ValueError, lambda: post.top_k(array, k=k), f"top_k avec {case}")
