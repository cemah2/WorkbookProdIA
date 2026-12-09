"""P16 · Is the difference real? A bootstrap interval (P16.3) and a permutation test (P16.4).

Both functions compare two lists of scores, for example the
validation accuracies of two training recipes, one value per seed:

    a = [76.5, 75.1, 77.0, 74.9, 76.2]     # recipe A, seeds 0 to 4
    b = [74.1, 75.3, 73.8, 74.6, 75.0]     # recipe B, the same seeds

``paired=True`` says that a[i] and b[i] belong together (same seed: same initialization, same
order of the batches), and works on the differences a[i] - b[i]. The lab (analyze.py) uses
your functions on the runs of the ablation.

Run the tests (a few seconds):
    python -m pytest modules/P16_methodologie/tests/test_stats.py -q
"""

from collections.abc import Sequence

import numpy as np

ALTERNATIVES = ("two-sided", "greater", "less")


def bootstrap_ci(
    a: Sequence[float],
    b: Sequence[float],
    *,
    paired: bool = False,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    rng: np.random.Generator | None = None,
) -> tuple[float, float, float]:
    """Percentile bootstrap confidence interval of ``mean(a) - mean(b)``.

    Returns ``(estimate, low, high)``: the observed difference of the means and the bounds of
    the interval, as Python floats.

    The resampling, in this order (it makes the result identical to
    ``scipy.stats.bootstrap(..., method="percentile")`` with the same generator):

    - ``paired=False``: ``ia = rng.integers(0, len(a), size=(n_resamples, len(a)))``, then
      ``ib = rng.integers(0, len(b), size=(n_resamples, len(b)))``; the bootstrap values are
      ``a[ia].mean(axis=1) - b[ib].mean(axis=1)`` (each sample resampled on its own);
    - ``paired=True``: with ``d = a - b``, ``i = rng.integers(0, len(d), size=(n_resamples,
      len(d)))``; the bootstrap values are ``d[i].mean(axis=1)`` (the pairs stay together).

    The bounds are the quantiles ``(1 - confidence) / 2`` and ``(1 + confidence) / 2`` of the
    bootstrap values, computed by ``np.quantile`` (its default, linear interpolation).
    ``rng=None`` creates a new generator, ``np.random.default_rng()`` (not reproducible).

    Raises:
        ValueError: if a sample is empty, has fewer than 2 values, is not 1-D or contains NaN
            or infinity; if ``paired`` and the lengths differ; if ``confidence`` is not in
            (0, 1) or ``n_resamples`` < 1.
    """
    raise NotImplementedError("P16.3")


def permutation_test(
    a: Sequence[float],
    b: Sequence[float],
    *,
    paired: bool = False,
    alternative: str = "two-sided",
    n_resamples: int = 9_999,
    rng: np.random.Generator | None = None,
) -> float:
    """p-value of a permutation test on the difference of the means, ``mean(a) - mean(b)``.

    Null hypothesis: the label "a" or "b" does not matter, so the values can be rearranged.

    - ``paired=False``: a rearrangement chooses which ``len(a)`` of the pooled values form
      group a (the others form group b); there are ``math.comb(len(a) + len(b), len(a))``;
    - ``paired=True``: a rearrangement swaps, or not, the two values of each pair, which flips
      the sign of the difference ``a[i] - b[i]``; there are ``2 ** len(a)``.

    The statistic of a rearrangement is the difference of the means of its two groups. With
    ``t`` the observed statistic and ``T`` that of a rearrangement, T is "at least as extreme"
    when ``T >= t - g`` (``alternative="greater"``), ``T <= t + g`` (``"less"``) or
    ``|T| >= |t| - g`` (``"two-sided"``), where ``g = 1e-10 * max(|x|)`` over all the values
    of a and b absorbs rounding errors: two sums of the same numbers in another order can
    differ in the last digit, and a tie must still count.

    - **Exact test**, when the number of rearrangements is ``<= n_resamples``: they are all
      enumerated (the observed one included) and the p-value is the share of them that are at
      least as extreme.
    - **Random test** otherwise: ``n_resamples`` rearrangements drawn with ``rng``, and the
      p-value is ``(C + 1) / (n_resamples + 1)``, where C counts those at least as extreme.

    ``rng=None`` creates ``np.random.default_rng()``. Returns a Python float in (0, 1].

    Raises:
        ValueError: if a sample is empty, not 1-D or contains NaN or infinity; if ``paired``
            and the lengths differ; if ``alternative`` is unknown or ``n_resamples`` < 1.
    """
    raise NotImplementedError("P16.4")
