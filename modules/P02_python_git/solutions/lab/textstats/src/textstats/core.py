"""Word frequencies of a text."""

from __future__ import annotations

import re
from collections import Counter

WORD = re.compile(r"[^\W_]+")


def tokenize(text: str) -> list[str]:
    """The words of ``text``, lower-cased: maximal runs of letters or digits."""
    return WORD.findall(text.lower())


def word_frequencies(
    text: str, top: int | None = None, min_length: int = 1
) -> list[tuple[str, int]]:
    """``(word, count)`` pairs, most frequent first, ties in alphabetical order."""
    if top is not None and top < 1:
        raise ValueError(f"top must be at least 1, got {top}")
    if min_length < 1:
        raise ValueError(f"min_length must be at least 1, got {min_length}")
    counts = Counter(word for word in tokenize(text) if len(word) >= min_length)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ranked if top is None else ranked[:top]
