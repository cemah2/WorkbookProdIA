"""P02 · Writing test cases that catch bugs: reference cases."""

from __future__ import annotations


def slugify_cases() -> list[tuple[str, str]]:
    """Return test cases ``(text, expected_slug)`` for the function ``slugify`` (P02.9).

    One case per rule of the specification, plus the edge cases (empty text, nothing
    but separators). The comment says which bug each case is there to catch.
    """
    return [
        ("hello world", "hello-world"),  # the given case: catches no bug by itself
        ("Hello World", "hello-world"),  # rule 2: lower-case
        ("été à Noël", "ete-a-noel"),  # rule 1: accents removed, not dropped
        ("deep   learning", "deep-learning"),  # rule 3: a RUN of spaces gives one dash
        ("model_v2_final", "model-v2-final"),  # rule 3: underscores are separators too
        ("Python 3.13", "python-3-13"),  # rule 3: digits are kept
        ("  --Bonjour!--  ", "bonjour"),  # rule 4: no dash at either end
        ("", ""),  # edge case: empty text
        ("!!! ???", ""),  # edge case: nothing but separators
    ]
