"""P02 · textstats: word frequencies of a text file, and its command-line interface.

Complete the functions in YOUR copy (mon_travail/P02_python_git/katas/textstats.py), then run:

    python -m pytest modules/P02_python_git/tests/test_textstats.py -q

This file becomes the heart of the `textstats` project you build in the lab (03_lab.md).
"""

from __future__ import annotations

import argparse
import json  # noqa: F401 (you will need these imports)
import re
import sys  # noqa: F401
from collections import Counter  # noqa: F401
from pathlib import Path  # noqa: F401

WORD = re.compile(r"[^\W_]+")  # Provided: a run of letters or digits (accents included)


def tokenize(text: str) -> list[str]:
    """Provided: the words of ``text``, lower-cased, in order.

    A word is a maximal run of letters or digits; everything else separates words.

    >>> tokenize("L'été 2026, déjà !")
    ['l', 'été', '2026', 'déjà']
    """
    return WORD.findall(text.lower())


def word_frequencies(
    text: str, top: int | None = None, min_length: int = 1
) -> list[tuple[str, int]]:
    """Count the words of ``text`` and return the most frequent ones (P02.7).

    Parameters
    ----------
    text : str
        Any text. Words are given by ``tokenize`` (lower-cased).
    top : int or None, default None
        Keep only the ``top`` most frequent words; ``None`` keeps them all.
    min_length : int, default 1
        Ignore the words shorter than ``min_length`` characters.

    Returns
    -------
    list of (str, int)
        ``(word, count)`` pairs, sorted by DECREASING count, then by word in
        alphabetical order when two counts are equal.

    Raises
    ------
    ValueError
        If ``top`` is not None and is smaller than 1, or if ``min_length`` is smaller than 1.

    Examples
    --------
    >>> word_frequencies("le chat et le chien et le rat", top=2)
    [('le', 3), ('et', 2)]
    """
    raise NotImplementedError("P02.7")


def build_parser() -> argparse.ArgumentParser:
    """Return the parser of ``textstats FILE [--top N] [--min-length N] [--json]`` (P02.8).

    - ``FILE``: path of a UTF-8 text file (positional argument);
    - ``--top N``: an integer, default 10;
    - ``--min-length N``: an integer, default 1;
    - ``--json``: a flag (``store_true``); without it the output is text.
    The parser's ``prog`` is ``"textstats"``.
    """
    raise NotImplementedError("P02.8")


def main(argv: list[str] | None = None) -> int:
    """Run the command line and return its exit code (P02.8).

    ``argv`` is the list of arguments WITHOUT the program name (``None``: ``sys.argv[1:]``).

    Behaviour:
    - prints the ``--top`` most frequent words of FILE (words of at least ``--min-length``
      characters), most frequent first, on standard output:
        * text mode: one line per word, ``word`` then a TAB then ``count``;
        * ``--json``: one JSON list of ``{"word": ..., "count": ...}`` objects, on one line;
      and returns 0;
    - if FILE does not exist: prints ``error: file not found: FILE`` on standard ERROR,
      prints nothing on standard output, and returns 1;
    - if the arguments are invalid (unknown option, ``--top abc``, ``--top 0``,
      ``--min-length 0``, no FILE...):
      argparse prints its usage message on standard error; ``main`` returns 2;
    - ``--help``: argparse prints the help on standard output; ``main`` returns 0.
    """
    raise NotImplementedError("P02.8")


if __name__ == "__main__":  # run as a script: python textstats.py FILE ...
    raise SystemExit(main())
