"""Tests of the P00 katas (modules/P00_mode_emploi/katas/premiers_pas.py).

Run them on YOUR code:    python -m pytest modules/P00_mode_emploi -q
On the reference:         python -m pytest modules/P00_mode_emploi -q --impl=ref
"""

import random

import pytest
from sklearn.metrics import accuracy_score

# ---------------------------------------------------------------------------
# P00.4 · min_max_scale
# ---------------------------------------------------------------------------


def test_min_max_scale_docstring_example(kata):
    m = kata("premiers_pas")
    result = m.min_max_scale([2.0, 4.0, 6.0])
    assert result == pytest.approx([0.0, 0.5, 1.0]), (
        f"min_max_scale([2.0, 4.0, 6.0]) : attendu [0.0, 0.5, 1.0], obtenu {result}"
    )


def test_min_max_scale_keeps_order_with_negative_values(kata):
    m = kata("premiers_pas")
    values = [5.0, -5.0, 0.0, 10.0]
    result = m.min_max_scale(values)
    expected = [2 / 3, 0.0, 1 / 3, 1.0]
    assert result == pytest.approx(expected), (
        f"min_max_scale({values}) : attendu {expected}, obtenu {result} "
        "(chaque valeur garde sa place ; le minimum est -5.0, le maximum 10.0)"
    )


def test_min_max_scale_constant_values_give_zeros(kata):
    m = kata("premiers_pas")
    result = m.min_max_scale([3.0, 3.0, 3.0])
    assert result == [0.0, 0.0, 0.0], (
        f"valeurs toutes égales : attendu [0.0, 0.0, 0.0], obtenu {result} "
        "(max - min vaut 0 : la docstring dit quoi renvoyer dans ce cas)"
    )


def test_min_max_scale_empty_list_raises_value_error(kata, expect_error):
    m = kata("premiers_pas")
    expect_error(ValueError, lambda: m.min_max_scale([]), "min_max_scale([])")


def test_min_max_scale_does_not_modify_its_input(kata):
    m = kata("premiers_pas")
    values = [1.0, 2.0, 3.0]
    result = m.min_max_scale(values)
    assert values == [1.0, 2.0, 3.0], (
        f"la liste d'entrée a été modifiée : attendu [1.0, 2.0, 3.0], elle vaut {values} "
        "(construis une nouvelle liste au lieu de modifier celle qu'on te donne)"
    )
    assert result is not values, "il faut renvoyer une NOUVELLE liste, pas la liste d'entrée"


# ---------------------------------------------------------------------------
# P00.5 · accuracy
# ---------------------------------------------------------------------------


def test_accuracy_docstring_example(kata):
    m = kata("premiers_pas")
    result = m.accuracy(["cat", "dog", "dog", "cat"], ["cat", "dog", "cat", "cat"])
    assert result == pytest.approx(0.75), f"attendu 0.75 (3 bonnes réponses sur 4), obtenu {result}"


def test_accuracy_matches_scikit_learn(kata):
    """The oracle: scikit-learn's accuracy_score, on random labels."""
    m = kata("premiers_pas")
    rng = random.Random(0)
    for n in (1, 7, 100):
        y_true = [rng.randint(0, 2) for _ in range(n)]
        y_pred = [rng.randint(0, 2) for _ in range(n)]
        expected = accuracy_score(y_true, y_pred)
        result = m.accuracy(y_true, y_pred)
        assert result == pytest.approx(expected), (
            f"sur {n} étiquettes aléatoires : attendu {expected} (scikit-learn), obtenu {result}"
        )


def test_accuracy_perfect_and_all_wrong(kata):
    m = kata("premiers_pas")
    assert m.accuracy([1, 2, 3], [1, 2, 3]) == pytest.approx(1.0), "tout juste : attendu 1.0"
    assert m.accuracy([1, 2, 3], [0, 0, 0]) == pytest.approx(0.0), "tout faux : attendu 0.0"


def test_accuracy_different_lengths_raise_value_error(kata, expect_error):
    m = kata("premiers_pas")
    expect_error(ValueError, lambda: m.accuracy([1, 2, 3], [1, 2]), "longueurs 3 et 2")


def test_accuracy_empty_lists_raise_value_error(kata, expect_error):
    m = kata("premiers_pas")
    expect_error(ValueError, lambda: m.accuracy([], []), "accuracy([], [])")


# ---------------------------------------------------------------------------
# P00.6 · word_count (a bug to fix)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("", 0, id="empty-text"),
        pytest.param("deep  learning", 2, id="two-spaces-in-a-row"),
        pytest.param("deep\nlearning", 2, id="line-break"),
        pytest.param("deep\tlearning  in\n production ", 4, id="tabs-and-trailing-space"),
    ],
)
def test_word_count(kata, text, expected):
    m = kata("premiers_pas")
    result = m.word_count(text)
    assert result == expected, f"word_count({text!r}) : attendu {expected}, obtenu {result}"
