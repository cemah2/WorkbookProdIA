"""Tests of the kata P12.7: PSI, Kolmogorov-Smirnov and the drift report.

Oracles: SciPy (``ks_2samp``, ``rel_entr``) and an independent binning written here.
"""

import math

import numpy as np
import pytest
from scipy import special, stats


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def zero_hint(got) -> str:
    """An extra hint when the PSI is not finite: a share of 0 was not bounded by eps."""
    if isinstance(got, float) and not math.isfinite(got):
        return " ; un inf ou un nan vient d'une part nulle : borne les parts par eps"
    return ""


def oracle_psi(reference, current, bins=10, eps=1e-4) -> float:
    """PSI = KL(q || p) + KL(p || q), with bins counted by comparisons (no searchsorted)."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    edges = np.unique(np.quantile(ref, np.arange(1, bins) / bins))

    def shares(x):
        index = (x[:, None] >= edges[None, :]).sum(axis=1)  # edges <= x
        return np.maximum(np.bincount(index, minlength=edges.size + 1) / x.size, eps)

    p, q = shares(ref), shares(cur)
    return float(np.sum(special.rel_entr(q, p) + special.rel_entr(p, q)))


def test_identical_samples_have_zero_psi(kata):
    x = np.random.default_rng(0).normal(size=2000)
    got = kata("drift").psi(x, x)
    if not isinstance(got, float) or abs(got) > 1e-12:
        fail(f"psi(x, x) : attendu le float 0.0, obtenu {got!r}")


def test_psi_by_hand(kata):
    """reference 1..10, bins=2: edge 5.5; current 6..15: everything in the upper bin."""
    got = kata("drift").psi(np.arange(1, 11), np.arange(6, 16), bins=2)
    want = (1e-4 - 0.5) * math.log(1e-4 / 0.5) + (1 - 0.5) * math.log(1 / 0.5)
    if not math.isclose(got, want, rel_tol=1e-9):
        fail(
            f"psi(1..10, 6..15, bins=2) : attendu {want:.6f} (proportions [0.5, 0.5] et "
            f"[0, 1], le 0 remplacé par eps), obtenu {got!r}"
        )


@pytest.mark.parametrize("shift, bins", [(0.0, 10), (0.3, 10), (1.0, 10), (0.5, 4), (2.0, 20)])
def test_psi_matches_the_oracle(kata, shift, bins):
    rng = np.random.default_rng(int(shift * 10) + bins)
    reference = rng.normal(size=5000)
    current = rng.normal(loc=shift, scale=1.2, size=800)
    got = kata("drift").psi(reference, current, bins=bins)
    want = oracle_psi(reference, current, bins=bins)
    if not math.isclose(got, want, rel_tol=1e-9, abs_tol=1e-12):
        fail(
            f"psi (décalage {shift}, {bins} intervalles) : attendu {want:.6f}, obtenu {got!r} ; "
            "intervalles aux quantiles de la RÉFÉRENCE ? bord intérieur dans l'intervalle "
            f"du dessus ?{zero_hint(got)}"
        )


def test_values_outside_the_reference_go_to_the_outer_bins(kata):
    reference = np.linspace(0, 1, 1000)
    current = np.full(200, 5.0)  # all far above the reference
    got = kata("drift").psi(reference, current)
    want = oracle_psi(reference, current)
    if not math.isclose(got, want, rel_tol=1e-9):
        fail(
            f"psi avec des valeurs hors de la plage de référence : attendu {want:.4f} (tout dans "
            f"le dernier intervalle, ouvert jusqu'à +inf), obtenu {got!r}{zero_hint(got)}"
        )


def test_a_value_on_an_inner_edge_goes_to_the_upper_bin(kata):
    """reference 0..4, bins=2: one inner edge, 2; the four 2s of the window are above it."""
    reference, current = np.arange(5), np.array([2, 2, 2, 2, 0])
    got = kata("drift").psi(reference, current, bins=2)
    want = oracle_psi(reference, current, bins=2)
    if not math.isclose(got, want, rel_tol=1e-9):
        fail(
            f"psi(0..4, [2, 2, 2, 2, 0], bins=2) : attendu {want:.4f} (bord intérieur 2 ; "
            f"parts [0.4, 0.6] et [0.2, 0.8]), obtenu {got!r} ; une valeur égale à un bord "
            f"va dans l'intervalle du dessus{zero_hint(got)}"
        )


def test_discrete_data_with_equal_quantiles(kata):
    reference = np.array([0] * 90 + [1] * 10)
    current = np.array([0] * 50 + [1] * 50)
    got = kata("drift").psi(reference, current)
    want = oracle_psi(reference, current)
    if not math.isclose(got, want, rel_tol=1e-9):
        fail(
            f"psi sur des données à deux valeurs : attendu {want:.4f} (bords en double "
            f"retirés par np.unique), obtenu {got!r}{zero_hint(got)}"
        )


def test_eps_is_used_for_empty_bins(kata):
    reference = np.arange(100.0)
    current = np.full(10, 3.0)
    got = kata("drift").psi(reference, current, eps=1e-3)
    want = oracle_psi(reference, current, eps=1e-3)
    if not math.isclose(got, want, rel_tol=1e-9):
        fail(f"psi avec eps=1e-3 : attendu {want:.4f}, obtenu {got!r}{zero_hint(got)}")


@pytest.mark.parametrize(
    "call, what",
    [
        (lambda d: d.psi([], [1.0]), "psi d'une référence vide"),
        (lambda d: d.psi([1.0, 2.0], []), "psi d'un échantillon courant vide"),
        (lambda d: d.psi([1.0, float("nan")], [1.0]), "psi avec un NaN"),
        (lambda d: d.psi([1.0, 2.0], [1.0], bins=1), "psi avec bins=1"),
        (lambda d: d.ks_statistic([], [1.0]), "ks_statistic d'un échantillon vide"),
    ],
)
def test_invalid_inputs(kata, expect_error, call, what):
    drift = kata("drift")
    expect_error(ValueError, lambda: call(drift), what)


@pytest.mark.parametrize(
    "seed, n, m, integers",
    [(1, 50, 60, False), (2, 300, 100, False), (3, 40, 40, True), (4, 1000, 7, True)],
)
def test_ks_statistic_matches_scipy(kata, seed, n, m, integers):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    b = rng.normal(loc=0.3, size=m)
    if integers:  # ties: many equal values
        a, b = np.round(a * 2), np.round(b * 2)
    got = kata("drift").ks_statistic(a, b)
    want = stats.ks_2samp(a, b).statistic
    if not isinstance(got, float) or not math.isclose(got, want, abs_tol=1e-12):
        fail(
            f"ks_statistic ({n} et {m} valeurs{', avec des égalités' if integers else ''}) : "
            f"attendu {want:.6f} (scipy.stats.ks_2samp), obtenu {got!r} ; F(x) = part des "
            "valeurs <= x ?"
        )


def test_ks_statistic_disjoint_samples(kata):
    got = kata("drift").ks_statistic([1, 2, 3], [4, 5, 6])
    if got != 1.0:
        fail(f"ks_statistic([1, 2, 3], [4, 5, 6]) : attendu 1.0, obtenu {got!r}")


@pytest.mark.parametrize(
    "seed, n, m, shift", [(5, 500, 200, 0.0), (6, 500, 200, 0.4), (7, 120, 3000, 0.1)]
)
def test_ks_test_matches_scipy_asymp(kata, seed, n, m, shift):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(size=n), rng.normal(loc=shift, size=m)
    d, p = kata("drift").ks_test(a, b)
    want = stats.ks_2samp(a, b, method="asymp")
    if not (
        math.isclose(d, want.statistic, abs_tol=1e-12)
        and math.isclose(p, want.pvalue, rel_tol=1e-9, abs_tol=1e-15)
    ):
        fail(
            f"ks_test : attendu (D, p) = ({want.statistic:.5f}, {want.pvalue:.3e}) "
            f"(ks_2samp, method='asymp'), obtenu ({d}, {p})"
        )


def test_drift_report(kata):
    rng = np.random.default_rng(8)
    reference = {
        "brightness": rng.normal(0.64, 0.08, 1765),
        "contrast": rng.normal(0.19, 0.06, 1765),
    }
    darker = {"brightness": rng.normal(0.45, 0.08, 400), "contrast": rng.normal(0.19, 0.06, 400)}
    report = kata("drift").drift_report(reference, darker)
    if list(report) != ["brightness", "contrast"]:
        fail(f"drift_report : attendu les clés ['brightness', 'contrast'], obtenu {list(report)}")
    for name, want in (("brightness", True), ("contrast", False)):
        row = report[name]
        if set(row) != {"psi", "ks", "p_value", "drift"}:
            fail(
                f"drift_report[{name!r}] : attendu les clés psi, ks, p_value, drift, "
                f"obtenu {set(row)}"
            )
        if row["drift"] is not want:
            fail(
                f"drift_report[{name!r}]['drift'] : attendu {want}, obtenu {row['drift']!r} "
                f"(psi {row['psi']:.3f}, p {row['p_value']:.2e})"
            )


def test_drift_needs_both_size_and_significance(kata):
    """Few images: a large PSI by chance is not a drift. Many: a tiny shift is not either."""
    drift = kata("drift")
    rng = np.random.default_rng(9)
    reference = rng.normal(size=2000)
    few = drift.drift_report({"x": reference}, {"x": rng.normal(size=12)}, psi_threshold=0.25)["x"]
    if few["drift"]:
        fail(
            f"12 images de la même loi : attendu drift False (p-value {few['p_value']:.2f} >= "
            f"alpha), obtenu True (psi {few['psi']:.2f})"
        )
    big = rng.normal(size=200_000)
    many = drift.drift_report({"x": big}, {"x": rng.normal(loc=0.05, size=200_000)})["x"]
    if many["drift"]:
        fail(
            f"décalage minuscule sur 200 000 valeurs : attendu drift False (psi {many['psi']:.4f} "
            f"< 0.25), obtenu True"
        )


def test_drift_report_missing_feature(kata, expect_error):
    drift = kata("drift")
    expect_error(
        KeyError,
        lambda: drift.drift_report({"a": [1.0, 2.0]}, {"b": [1.0]}),
        "drift_report sans la variable 'a' dans current",
    )
