import pytest

from textstats.core import tokenize, word_frequencies


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Le chat", ["le", "chat"]),
        ("L'été 2026", ["l", "été", "2026"]),
        ("a_b", ["a", "b"]),
        ("", []),
    ],
)
def test_tokenize(text, expected):
    assert tokenize(text) == expected


def test_word_frequencies_sorted_by_count_then_word():
    assert word_frequencies("b a b c a b", top=2) == [("b", 3), ("a", 2)]


def test_word_frequencies_rejects_top_zero():
    with pytest.raises(ValueError):
        word_frequencies("a", top=0)
