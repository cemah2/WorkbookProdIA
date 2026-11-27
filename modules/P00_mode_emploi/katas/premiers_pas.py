"""P00 · First steps: three tiny katas to learn the routine of the workbook.

Complete each function in YOUR copy of this file
(mon_travail/P00_mode_emploi/katas/premiers_pas.py), then run:

    python -m pytest modules/P00_mode_emploi -q
"""

from __future__ import annotations


def min_max_scale(values: list[float]) -> list[float]:
    """Rescale numbers linearly so that the smallest becomes 0 and the largest becomes 1 (P00.4).

    Each value ``v`` becomes ``(v - min) / (max - min)``.

    Parameters
    ----------
    values : list of float
        The numbers to rescale. The list itself must not be modified.

    Returns
    -------
    list of float
        A NEW list, with the same length and order as ``values``.
        If all the values are equal (``max == min``), return a list of ``0.0``.

    Raises
    ------
    ValueError
        If ``values`` is empty.

    Examples
    --------
    >>> min_max_scale([2.0, 4.0, 6.0])
    [0.0, 0.5, 1.0]
    """
    raise NotImplementedError("P00.4")


def accuracy(y_true: list, y_pred: list) -> float:
    """Fraction of predictions equal to the true labels (P00.5).

    Parameters
    ----------
    y_true : list
        The true labels (numbers or strings).
    y_pred : list
        The predicted labels, in the same order.

    Returns
    -------
    float
        Number of positions where ``y_true[i] == y_pred[i]``, divided by the number of labels.

    Raises
    ------
    ValueError
        If the two lists do not have the same length, or if they are empty.

    Examples
    --------
    >>> accuracy(["cat", "dog", "dog", "cat"], ["cat", "dog", "cat", "cat"])
    0.75
    """
    raise NotImplementedError("P00.5")


def word_count(text: str) -> int:
    """Number of words in ``text`` (P00.6: this function has a bug, find it and fix it).

    A word is a sequence of characters without whitespace. Whitespace means spaces,
    tabs and line breaks, and there can be several of them in a row.

    Examples
    --------
    >>> word_count("hello world")
    2
    >>> word_count("")
    0
    """
    return len(text.split(" "))
