"""P02 · Writing test cases that catch bugs.

This time you do not write the function: you write its TEST CASES. The test file runs
your cases on a correct `slugify` (they must all pass) and on six BUGGY versions of it
(each bug must be caught by at least one of your cases).

Complete the function in YOUR copy (mon_travail/P02_python_git/katas/slug_cases.py), then run:

    python -m pytest modules/P02_python_git/tests/test_slug_cases.py -q
"""

from __future__ import annotations


def slugify_cases() -> list[tuple[str, str]]:
    """Return test cases ``(text, expected_slug)`` for the function ``slugify`` (P02.9).

    ``slugify(text)`` turns a title into a "slug", the readable identifier used in web
    addresses and file names:
    ``slugify("Café du Port, 2e édition !") == "cafe-du-port-2e-edition"``.
    Its specification, rule by rule:

    1. accents are removed: "é" becomes "e", "ç" becomes "c"; the other non-ASCII
       characters disappear, without leaving a separator: "œ", "æ" and "€" are not
       letters with an accent, so "Œuvre" gives "uvre" and "a€b" gives "ab";
    2. letters are lower-cased;
    3. letters a-z and digits 0-9 are kept; every RUN of other characters (spaces,
       punctuation, underscores, dashes...) becomes ONE dash "-";
    4. there is no dash at the beginning or at the end.

    Returns
    -------
    list of (str, str)
        At least 6 pairs ``(text, expected_slug)``. Every expected slug must follow the
        specification above. Think of the cases that would reveal a mistake in each rule.

    Examples
    --------
    A first case, which alone catches none of the six bugs (keep it, and add yours):

        ("hello world", "hello-world")
    """
    raise NotImplementedError("P02.9")
