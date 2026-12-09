"""P16 · Is the difference real? A bootstrap interval (P16.3) and a permutation test (P16.4).

Reference implementation. Both functions compare two lists of scores, for example the
validation accuracies of two training recipes, one value per seed:

    a = [76.5, 75.1, 77.0, 74.9, 76.2]     # recipe A, seeds 0 to 4
    b = [74.1, 75.3, 73.8, 74.6, 75.0]     # recipe B, the same seeds

``paired=True`` says that a[i] and b[i] belong together (same seed: same initialization, same
order of the batches), and works on the differences a[i] - b[i]. The lab (analyze.py) uses
your functions on the runs of the ablation.

Run the tests (a few seconds):
    python -m pytest modules/P16_methodologie/tests/test_stats.py -q
"""

import itertools
import math
from collections.abc import Sequence

import numpy as np

ALTERNATIVES = ("two-sided", "greater", "less")


def _as_sample(values: Sequence[float], name: str) -> np.ndarray:
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or len(x) == 0:
        raise ValueError(f"{name} must be a non-empty 1-D sequence, got shape {x.shape}")
    if not np.all(np.isfinite(x)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return x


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
    a = _as_sample(a, "a")
    b = _as_sample(b, "b")
    if len(a) < 2 or len(b) < 2:
        raise ValueError(f"each sample needs at least 2 values, got {len(a)} and {len(b)}")
    if paired and len(a) != len(b):
        raise ValueError(f"paired samples must have the same length, got {len(a)} and {len(b)}")
    if not 0 < confidence < 1:
        raise ValueError(f"confidence must be in (0, 1), got {confidence}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    rng = np.random.default_rng() if rng is None else rng

    estimate = float(a.mean() - b.mean())
    if paired:
        d = a - b
        i = rng.integers(0, len(d), size=(n_resamples, len(d)))
        values = d[i].mean(axis=1)  # (n_resamples,)
    else:
        ia = rng.integers(0, len(a), size=(n_resamples, len(a)))
        ib = rng.integers(0, len(b), size=(n_resamples, len(b)))
        values = a[ia].mean(axis=1) - b[ib].mean(axis=1)
    low, high = np.quantile(values, [(1 - confidence) / 2, (1 + confidence) / 2])
    return estimate, float(low), float(high)


def _null_statistics(
    a: np.ndarray, b: np.ndarray, paired: bool, n_resamples: int, rng: np.random.Generator
) -> tuple[np.ndarray, bool]:
    """Statistics of the rearrangements, and whether they are all of them (an exact test)."""
    if paired:
        d = a - b
        n = len(d)
        if 2**n <= n_resamples:  # every way to swap (or not) the two values of each pair
            signs = np.array(list(itertools.product((1.0, -1.0), repeat=n)))  # (2**n, n)
            return (signs * d).mean(axis=1), True
        signs = rng.choice((1.0, -1.0), size=(n_resamples, n))
        return (signs * d).mean(axis=1), False
    pooled = np.concatenate([a, b])
    n, n_a = len(pooled), len(a)
    if math.comb(n, n_a) <= n_resamples:  # every way to choose which values form group a
        total = pooled.sum()
        sums_a = np.array([pooled[list(c)].sum() for c in itertools.combinations(range(n), n_a)])
        return sums_a / n_a - (total - sums_a) / (n - n_a), True
    orders = np.argsort(rng.random((n_resamples, n)), axis=1)  # one random permutation per row
    shuffled = pooled[orders]
    return shuffled[:, :n_a].mean(axis=1) - shuffled[:, n_a:].mean(axis=1), False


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
    a = _as_sample(a, "a")
    b = _as_sample(b, "b")
    if paired and len(a) != len(b):
        raise ValueError(f"paired samples must have the same length, got {len(a)} and {len(b)}")
    if alternative not in ALTERNATIVES:
        raise ValueError(f"alternative must be one of {ALTERNATIVES}, got {alternative!r}")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    rng = np.random.default_rng() if rng is None else rng

    observed = float(a.mean() - b.mean())
    null, exact = _null_statistics(a, b, paired, n_resamples, rng)
    gamma = 1e-10 * float(max(np.abs(a).max(), np.abs(b).max()))  # rounding errors
    if alternative == "greater":
        extreme = null >= observed - gamma
    elif alternative == "less":
        extreme = null <= observed + gamma
    else:
        extreme = np.abs(null) >= abs(observed) - gamma
    if exact:
        return float(extreme.mean())
    return float((extreme.sum() + 1) / (len(null) + 1))
