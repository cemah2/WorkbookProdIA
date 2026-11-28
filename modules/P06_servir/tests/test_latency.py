"""Tests of P06.9 (modules/P06_servir/katas/latency.py): percentiles and throughput.

Oracle: np.percentile (linear interpolation, its default method)."""

import math

import numpy as np
import pytest

QS = [0, 1, 25, 50, 90, 95, 99, 99.9, 100]


def test_percentile_matches_numpy(kata):
    percentile = kata("latency").percentile
    rng = np.random.default_rng(0)
    for n in (1, 2, 7, 100, 1001):
        values = rng.lognormal(mean=2.5, sigma=0.6, size=n).tolist()  # latency-like, skewed
        for q in QS:
            got, expected = percentile(values, q), float(np.percentile(values, q))
            if not math.isclose(got, expected, rel_tol=1e-12, abs_tol=1e-12):
                pytest.fail(
                    f"percentile de {n} valeurs, q={q} : attendu {expected:.6f}, obtenu {got}",
                    pytrace=False,
                )


def test_worked_example(kata):
    got = kata("latency").percentile([2, 4, 4, 4, 5, 5, 7, 9], 90)
    if not math.isclose(got, 7.6):
        pytest.fail(
            f"percentile 90 de [2, 4, 4, 4, 5, 5, 7, 9] : attendu 7.6, obtenu {got}", pytrace=False
        )


def test_input_is_left_untouched_and_any_sequence_works(kata):
    percentile = kata("latency").percentile
    values = [30.0, 10.0, 20.0]
    percentile(values, 50)
    if values != [30.0, 10.0, 20.0]:
        pytest.fail(
            f"liste passée à percentile : attendu inchangée [30.0, 10.0, 20.0], obtenu {values}",
            pytrace=False,
        )
    sequences = (("tuple", (30.0, 10.0, 20.0)), ("tableau NumPy", np.array([30.0, 10.0, 20.0])))
    for kind, seq in sequences:
        got = percentile(seq, 50)
        if not math.isclose(got, 20.0):
            pytest.fail(
                f"percentile 50 d'un {kind} (30, 10, 20) : attendu 20.0, obtenu {got}",
                pytrace=False,
            )


@pytest.mark.parametrize(
    ("values", "q", "what"),
    [
        ([], 50, "liste vide"),
        (np.array([]), 50, "tableau NumPy vide"),
        ([1.0, 2.0], -1, "q = -1"),
        ([1.0, 2.0], 100.5, "q = 100.5"),
    ],
    ids=["liste-vide", "numpy-vide", "q-negatif", "q-trop-grand"],
)
def test_percentile_errors(kata, expect_error, values, q, what):
    percentile = kata("latency").percentile
    expect_error(ValueError, lambda: percentile(values, q), f"percentile, {what}")


def test_summarize_matches_numpy(kata):
    summarize = kata("latency").summarize
    rng = np.random.default_rng(1)
    latencies = rng.lognormal(mean=-4.5, sigma=0.5, size=500)  # seconds, around 11 ms
    got = summarize(latencies.tolist(), duration_s=6.25)
    ms = latencies * 1000
    expected = {
        "count": 500.0,
        "mean_ms": float(ms.mean()),
        "p50_ms": float(np.percentile(ms, 50)),
        "p95_ms": float(np.percentile(ms, 95)),
        "p99_ms": float(np.percentile(ms, 99)),
        "max_ms": float(ms.max()),
        "throughput_rps": 80.0,
    }
    if not isinstance(got, dict) or set(got) != set(expected):
        keys = sorted(got) if isinstance(got, dict) else type(got).__name__
        pytest.fail(f"clés du résumé : attendu {sorted(expected)}, obtenu {keys}", pytrace=False)
    for key, value in expected.items():
        if not math.isclose(got[key], value, rel_tol=1e-9):
            pytest.fail(f"résumé, {key} : attendu {value:.4f}, obtenu {got[key]}", pytrace=False)


@pytest.mark.parametrize(
    ("latencies", "duration", "what"),
    [
        ([], 1.0, "aucune latence"),
        ([0.01, -0.002], 1.0, "une latence négative"),
        ([0.01, float("nan")], 1.0, "une latence NaN"),
        ([0.01, 0.02], 0.0, "une durée nulle"),
    ],
    ids=["vide", "negative", "nan", "duree-nulle"],
)
def test_summarize_errors(kata, expect_error, latencies, duration, what):
    summarize = kata("latency").summarize
    expect_error(ValueError, lambda: summarize(latencies, duration), f"summarize avec {what}")
