"""The drift of the inputs: YOUR function ``psi`` of kata P12.7, copied here (J3).

Copy its body from your kata (``mon_travail/P12_servir_surveiller/katas/drift.py``); if it
calls helper functions of the kata, copy them too. The API computes, every 50 images, the
PSI of the brightness and of the contrast of the last 200 images against the training
images (``reference.npz``), and exposes it as ``trivision_input_psi{feature}``.
"""

import numpy as np  # noqa: F401 (you will need it)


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
    raise NotImplementedError("PJ3 J3: copy your function psi of kata P12.7")
