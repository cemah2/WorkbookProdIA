"""Tests of P02.9 (modules/P02_python_git/katas/slug_cases.py): your cases against six bugs.

This is a small "mutation testing": a mutant is a copy of the function with ONE bug.
Good test cases "kill" every mutant (at least one case fails on it).
"""

import re
import unicodedata

import pytest


def slugify(text: str) -> str:
    """The correct implementation (the specification is in the docstring of the kata)."""
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "-", text)
    return text.strip("-")


def no_lowercase(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return re.sub(r"[^a-zA-Z0-9]+", "-", text).strip("-")


def accents_dropped(text: str) -> str:
    text = text.lower()  # forgets to fold the accents: "é" is treated as a separator
    return re.sub(r"[^a-z0-9]+", "-", text).strip("-")


def one_dash_per_character(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]", "-", text).strip("-")  # no "+": "a  b" gives "a--b"


def keeps_underscores(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"\W+", "-", text).strip("-")  # \w includes "_"


def drops_digits(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z]+", "-", text).strip("-")


def no_strip(text: str) -> str:
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii").lower()
    return re.sub(r"[^a-z0-9]+", "-", text)


MUTANTS = {
    "ne met pas les lettres en minuscules (règle 2)": no_lowercase,
    "supprime les lettres accentuées au lieu de retirer leur accent (règle 1)": accents_dropped,
    "met un tiret par caractère séparateur, pas un par suite de séparateurs (règle 3)": (
        one_dash_per_character
    ),
    "garde les tirets bas « _ » (règle 3)": keeps_underscores,
    "supprime les chiffres (règle 3)": drops_digits,
    "laisse les tirets au début et à la fin (règle 4)": no_strip,
}


def learner_cases(kata):
    m = kata("slug_cases")
    cases = m.slugify_cases()
    if not isinstance(cases, list) or not all(
        isinstance(c, tuple) and len(c) == 2 and all(isinstance(x, str) for x in c) for c in cases
    ):
        pytest.fail(
            f"attendu une liste de paires (texte, slug) de chaînes, obtenu {cases!r}", pytrace=False
        )
    return cases


def test_at_least_six_cases(kata):
    cases = learner_cases(kata)
    assert len(cases) >= 6, f"attendu au moins 6 cas, obtenu {len(cases)}"


def test_every_case_follows_the_specification(kata):
    for text, expected in learner_cases(kata):
        correct = slugify(text)
        assert expected == correct, (
            f"ton cas ({text!r}, {expected!r}) est faux : attendu le slug {correct!r} "
            "d'après la spécification"
        )


@pytest.mark.parametrize("bug", list(MUTANTS), ids=[f.__name__ for f in MUTANTS.values()])
def test_each_bug_is_caught(kata, bug):
    mutant = MUTANTS[bug]
    cases = learner_cases(kata)
    caught = [text for text, expected in cases if mutant(text) != expected]
    assert caught, (
        f"attendu au moins un cas qui détecte le bug « {bug} », obtenu aucun : "
        "ajoute un cas où ce bug changerait le résultat"
    )
