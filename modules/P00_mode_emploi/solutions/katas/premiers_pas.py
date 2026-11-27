"""P00 · First steps: reference implementation of the three katas."""

from __future__ import annotations


def min_max_scale(values: list[float]) -> list[float]:
    """Rescale numbers linearly so that the smallest becomes 0 and the largest becomes 1 (P00.4).

    See the stub (katas/premiers_pas.py) for the full contract.
    """
    if not values:
        raise ValueError("min_max_scale needs at least one value")
    low, high = min(values), max(values)
    if high == low:
        # Nothing to scale: every value is both the minimum and the maximum.
        return [0.0] * len(values)
    span = high - low
    # A list comprehension builds a NEW list: the input list is left untouched.
    return [(v - low) / span for v in values]


def accuracy(y_true: list, y_pred: list) -> float:
    """Fraction of predictions equal to the true labels (P00.5).

    See the stub (katas/premiers_pas.py) for the full contract.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"y_true has {len(y_true)} labels but y_pred has {len(y_pred)}")
    if not y_true:
        raise ValueError("accuracy needs at least one label")
    correct = sum(t == p for t, p in zip(y_true, y_pred, strict=True))
    return correct / len(y_true)


def word_count(text: str) -> int:
    """Number of words in ``text`` (P00.6, bug fixed).

    ``str.split()`` without argument splits on ANY run of whitespace (spaces, tabs,
    line breaks) and ignores leading and trailing whitespace: "" gives [], so 0 words.
    ``text.split(" ")`` splits on every single space: "a  b" gives ["a", "", "b"].
    """
    return len(text.split())
