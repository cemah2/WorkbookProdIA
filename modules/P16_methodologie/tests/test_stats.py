"""Tests of P16.3 and P16.4 (katas/stats.py): bootstrap interval and permutation test.

Oracles: SciPy 1.16 ``scipy.stats.bootstrap(method="percentile")``, identical with the same
generator when the contract is followed; ``scipy.stats.permutation_test``, exact when every
rearrangement is enumerated (``"independent"`` and ``"samples"`` permutation types); the
two-sided test of the contract (|T| >= |t|) is SciPy's ``"greater"`` test on |mean(a) - mean(b)|."""

import math

import numpy as np
import pytest
from scipy import stats

A = [76.5, 75.1, 77.0, 74.9, 76.2]
B = [74.1, 75.3, 73.8, 74.6, 75.0]


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def diff_of_means(x, y, axis=-1):
    return np.mean(x, axis=axis) - np.mean(y, axis=axis)


def abs_diff_of_means(x, y, axis=-1):
    return np.abs(np.mean(x, axis=axis) - np.mean(y, axis=axis))


def scipy_ci(a, b, paired, n, confidence, seed):
    res = stats.bootstrap(
        (np.asarray(a), np.asarray(b)),
        diff_of_means,
        method="percentile",
        paired=paired,
        n_resamples=n,
        confidence_level=confidence,
        rng=np.random.default_rng(seed),
        vectorized=True,
    )
    return res.confidence_interval.low, res.confidence_interval.high


# ---------------------------------------------------------------- P16.3 · bootstrap


@pytest.mark.parametrize("paired", [False, True])
@pytest.mark.parametrize("confidence", [0.95, 0.9])
def test_bootstrap_matches_scipy(kata, paired, confidence):
    got = kata("stats").bootstrap_ci(
        A, B, paired=paired, n_resamples=2000, confidence=confidence, rng=np.random.default_rng(3)
    )
    low, high = scipy_ci(A, B, paired, 2000, confidence, 3)
    if not isinstance(got, tuple) or len(got) != 3:
        fail(
            "bootstrap_ci : attendu un tuple (estimation, borne basse, borne haute), "
            f"obtenu {got!r}"
        )
    est, lo, hi = got
    if not math.isclose(est, np.mean(A) - np.mean(B), abs_tol=1e-12):
        fail(
            f"estimation : attendu mean(a) - mean(b) = {np.mean(A) - np.mean(B):.4f}, obtenu {est}"
        )
    if not (math.isclose(lo, low, abs_tol=1e-9) and math.isclose(hi, high, abs_tol=1e-9)):
        fail(
            f"intervalle (paired={paired}, confiance {confidence}, graine 3) : attendu "
            f"[{low:.4f}, {high:.4f}] (scipy.stats.bootstrap, méthode percentile), obtenu "
            f"[{lo:.4f}, {hi:.4f}] (relis la docstring : l'ordre des tirages, et le calcul des "
            "percentiles)"
        )


def test_bootstrap_unequal_sizes_and_lists(kata):
    a = [0.71, 0.74, 0.69, 0.73, 0.75, 0.70, 0.72]
    b = [0.68, 0.70, 0.66]
    est, lo, hi = kata("stats").bootstrap_ci(a, b, n_resamples=3000, rng=np.random.default_rng(1))
    low, high = scipy_ci(a, b, False, 3000, 0.95, 1)
    if not (math.isclose(lo, low, abs_tol=1e-12) and math.isclose(hi, high, abs_tol=1e-12)):
        fail(f"tailles 7 et 3 : attendu [{low:.6f}, {high:.6f}], obtenu [{lo:.6f}, {hi:.6f}]")
    if not all(isinstance(v, float) for v in (est, lo, hi)):
        fail(
            "bootstrap_ci : attendu trois float Python, obtenu "
            f"{[type(v).__name__ for v in (est, lo, hi)]}"
        )


def test_bootstrap_paired_is_narrower_with_correlated_seeds(kata):
    rng = np.random.default_rng(0)
    seed_effect = rng.normal(0, 2.0, 8)  # the same seed helps or hurts both recipes
    a = 75 + seed_effect + rng.normal(0, 0.2, 8) + 0.5
    b = 75 + seed_effect + rng.normal(0, 0.2, 8)
    f = kata("stats").bootstrap_ci
    _, lo_i, hi_i = f(a, b, paired=False, n_resamples=4000, rng=np.random.default_rng(5))
    _, lo_p, hi_p = f(a, b, paired=True, n_resamples=4000, rng=np.random.default_rng(5))
    if not hi_p - lo_p < 0.5 * (hi_i - lo_i):
        fail(
            f"graines corrélées : attendu un intervalle apparié bien plus étroit, obtenu "
            f"{hi_p - lo_p:.3f} (apparié) contre {hi_i - lo_i:.3f} (indépendant)"
        )


@pytest.mark.parametrize(
    "bad",
    [
        ("a vide", lambda f: f([], B)),
        ("une seule valeur", lambda f: f([1.0], B)),
        ("appariés de longueurs différentes", lambda f: f(A, B[:4], paired=True)),
        ("confidence = 1.5", lambda f: f(A, B, confidence=1.5)),
        ("un NaN", lambda f: f([1.0, float("nan"), 2.0], B)),
        ("n_resamples = 0", lambda f: f(A, B, n_resamples=0)),
    ],
    ids=lambda bad: bad[0],
)
def test_bootstrap_rejects_bad_inputs(kata, expect_error, bad):
    name, call = bad
    f = kata("stats").bootstrap_ci
    expect_error(ValueError, lambda: call(f), f"bootstrap_ci avec {name}")


# ---------------------------------------------------------------- P16.4 · permutation test


def scipy_p(a, b, paired, alternative):
    kind = "samples" if paired else "independent"
    if alternative == "two-sided":
        res = stats.permutation_test(
            (np.asarray(a), np.asarray(b)),
            abs_diff_of_means,
            permutation_type=kind,
            alternative="greater",
            n_resamples=np.inf,
            vectorized=True,
        )
    else:
        res = stats.permutation_test(
            (np.asarray(a), np.asarray(b)),
            diff_of_means,
            permutation_type=kind,
            alternative=alternative,
            n_resamples=np.inf,
            vectorized=True,
        )
    return float(res.pvalue)


@pytest.mark.parametrize("alternative", ["two-sided", "greater", "less"])
@pytest.mark.parametrize("paired", [False, True])
def test_permutation_exact_matches_scipy(kata, paired, alternative):
    got = kata("stats").permutation_test(A, B, paired=paired, alternative=alternative)
    want = scipy_p(A, B, paired, alternative)
    if not isinstance(got, float) or not math.isclose(got, want, abs_tol=1e-12):
        fail(
            f"test exact (paired={paired}, {alternative}) : attendu p = {want:.6f} (SciPy, "
            f"toutes les répartitions), obtenu {got!r}"
        )


def test_permutation_two_sided_unequal_sizes(kata):
    # 7 and 4 values: the null distribution of the difference is not symmetric, so the
    # contract's two-sided p (|T| >= |t|) differs from twice the smaller one-sided p
    a = [76.5, 75.1, 77.0, 74.9, 76.2, 75.8, 80.1]
    b = [74.1, 75.3, 73.8, 74.6]
    want = scipy_p(a, b, False, "two-sided")  # 12 rearrangements out of 330
    got = kata("stats").permutation_test(a, b)
    if not isinstance(got, float) or not math.isclose(got, want, abs_tol=1e-12):
        fail(
            f"groupes de 7 et 4 valeurs, bilatéral : attendu p = {want:.6f}, obtenu {got!r} "
            "(bilatéral, au sens du contrat : la part des répartitions où |T| >= |t|)"
        )


def test_permutation_counts_ties(kata):
    # accuracies on 378 images: several rearrangements give the same difference, and a sum in
    # another order differs in the last digit
    a = [0.7646, 0.7619, 0.7593, 0.7672, 0.7619, 0.7566]
    b = [0.7593, 0.7646, 0.7566, 0.7619, 0.7540, 0.7593]
    exact = {"two-sided": 1 / 3, "greater": 1 / 6}  # counted with integers (x 10 000), by hand
    for alt in ("two-sided", "greater"):
        got = kata("stats").permutation_test(a, b, alternative=alt)
        want = exact[alt]
        if not math.isclose(got, want, abs_tol=1e-12):
            fail(
                f"ex aequo ({alt}) : attendu p = {want:.6f}, obtenu {got:.6f} (une répartition "
                "de même différence compte comme « au moins aussi extrême », à l'arrondi près)"
            )


def test_permutation_paired_minimum_p(kata):
    a = [80.0, 81.0, 82.0, 83.0, 84.0]
    b = [70.0, 71.0, 72.0, 73.0, 74.0]  # a wins by 10 points with every seed
    got = kata("stats").permutation_test(a, b, paired=True)
    if not math.isclose(got, 2 / 32, abs_tol=1e-12):
        fail(
            f"5 paires, a gagne toujours : attendu p = 2/32 = 0.0625 (32 façons d'échanger, "
            f"2 aussi extrêmes), obtenu {got}"
        )


def test_permutation_random_close_to_exact(kata):
    rng = np.random.default_rng(4)
    a = rng.normal(0.3, 1.0, 9)
    b = rng.normal(0.0, 1.0, 9)  # C(18, 9) = 48 620 rearrangements: more than n_resamples
    perm = kata("stats").permutation_test
    got = perm(a, b, n_resamples=4000, rng=np.random.default_rng(0))
    again = perm(a, b, n_resamples=4000, rng=np.random.default_rng(0))
    want = scipy_p(a, b, False, "two-sided")
    if got != again:
        fail(f"même graine : attendu le même p, obtenu {got} puis {again}")
    if abs(got - want) > 0.03:
        fail(
            f"test aléatoire (4 000 répartitions) : attendu p proche du p exact {want:.4f}, "
            f"obtenu {got:.4f}"
        )
    k = round(got * 4001) - 1
    if not math.isclose(got, (k + 1) / 4001, abs_tol=1e-12):
        fail(f"test aléatoire : attendu p = (C + 1) / (n_resamples + 1), obtenu {got}")


def test_permutation_random_p_never_zero(kata):
    a = list(range(100, 112))
    b = list(range(0, 12))  # extremely different groups
    got = kata("stats").permutation_test(a, b, n_resamples=500, rng=np.random.default_rng(1))
    if not math.isclose(got, 1 / 501, abs_tol=1e-12):
        fail(
            f"aucune répartition tirée n'est aussi extrême : attendu p = 1/501 (formule "
            f"(C + 1)/(B + 1), jamais 0), obtenu {got}"
        )


@pytest.mark.parametrize(
    "bad",
    [
        ("alternative = 'bigger'", lambda f: f(A, B, alternative="bigger")),
        ("appariés de longueurs différentes", lambda f: f(A, B[:3], paired=True)),
        ("b vide", lambda f: f(A, [])),
        ("un infini", lambda f: f(A, [1.0, float("inf")])),
    ],
    ids=lambda bad: bad[0],
)
def test_permutation_rejects_bad_inputs(kata, expect_error, bad):
    name, call = bad
    f = kata("stats").permutation_test
    expect_error(ValueError, lambda: call(f), f"permutation_test avec {name}")
