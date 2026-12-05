"""P12 · Detect data drift: the PSI and the Kolmogorov-Smirnov test (P12.7).

A model learns from the data of its training; in production, the inputs change (a new
camera, the lighting of the line, another supplier). This kata compares a window of
production values (``current``) with the values seen at training time (``reference``),
one feature at a time: the mean brightness of the image, the confidence of the model...

Run the tests:
    python -m pytest modules/P12_servir_surveiller/tests/test_drift.py -q
"""

import numpy as np
from scipy import stats  # noqa: F401 (you will need it)


def psi(reference, current, *, bins: int = 10, eps: float = 1e-4) -> float:
    """Population Stability Index of ``current`` against ``reference``.

    1. Bin edges: the quantiles of ``reference`` at 1/bins, 2/bins, ..., (bins-1)/bins
       (``np.quantile``, default method), duplicates removed (``np.unique``: discrete data
       can give equal quantiles); the first bin starts at -inf and the last ends at +inf,
       so that every value of ``current`` falls in a bin, even outside the reference range.
    2. A value ``x`` goes to the bin whose lower edge is the largest edge <= x (an interior
       edge belongs to the bin ABOVE it, like ``np.searchsorted(edges, x, side="right")``).
    3. ``p_i`` and ``q_i``: the proportions of ``reference`` and ``current`` in bin ``i``,
       each replaced by ``eps`` where it is smaller (an empty bin would give log(0)).
    4. ``PSI = sum_i (q_i - p_i) * ln(q_i / p_i)``, returned as a Python float, >= 0.

    Usual reading: below 0.1, stable; 0.1 to 0.25, a moderate shift; above 0.25, a large
    shift, to investigate.

    Raises:
        ValueError: if ``reference`` or ``current`` is empty or contains NaN, or if
            ``bins < 2``.

    Example:
        >>> psi([1, 2, 3, 4], [1, 2, 3, 4], bins=2)
        0.0
    """
    raise NotImplementedError("P12.7")


def ks_statistic(a, b) -> float:
    """Two-sample Kolmogorov-Smirnov statistic: ``D = max_x |F_a(x) - F_b(x)|``.

    ``F_a(x)`` is the empirical CDF of ``a``: the share of its values <= x. The maximum is
    reached at one of the observed values, so it is enough to evaluate both CDFs at every
    value of ``a`` and ``b`` (``np.searchsorted(sorted_a, values, side="right") / len(a)``).
    Returned as a Python float in [0, 1].

    Raises:
        ValueError: if ``a`` or ``b`` is empty or contains NaN.

    Example:
        >>> ks_statistic([1, 2, 3], [4, 5, 6])
        1.0
    """
    raise NotImplementedError("P12.7")


def ks_test(a, b) -> tuple[float, float]:
    """``(D, p_value)`` of the two-sample Kolmogorov-Smirnov test, two-sided.

    ``D`` is ``ks_statistic(a, b)``. The p-value comes from the asymptotic distribution of
    the statistic, the one SciPy uses with ``method="asymp"``:
    ``scipy.stats.kstwo.sf(D, round(n * m / (n + m)))``, with ``n`` and ``m`` the sizes of
    the two samples. A small p-value says that a difference this large would be rare if
    both samples came from the same distribution. Both values are Python floats.

    Raises:
        ValueError: as ``ks_statistic``.
    """
    raise NotImplementedError("P12.7")


def drift_report(
    reference: dict[str, np.ndarray],
    current: dict[str, np.ndarray],
    *,
    psi_threshold: float = 0.25,
    alpha: float = 0.01,
    bins: int = 10,
) -> dict[str, dict[str, float | bool]]:
    """Compare every feature of ``reference`` with the same feature of ``current``.

    Returns, for each feature name of ``reference`` (in its order), the dictionary
    ``{"psi": ..., "ks": D, "p_value": ..., "drift": ...}``. ``drift`` is True when the
    shift is both LARGE (``psi >= psi_threshold``) and UNLIKELY TO BE CHANCE
    (``p_value < alpha``): with a few dozen images, the PSI alone moves a lot by chance;
    with tens of thousands, the KS test alone flags differences too small to matter.

    Raises:
        KeyError: if a feature of ``reference`` is missing from ``current``.
        ValueError: as ``psi`` and ``ks_test``.
    """
    raise NotImplementedError("P12.7")
