"""Tests of P02.7 and P02.8 (modules/P02_python_git/katas/textstats.py)."""

import json
import random
from collections import Counter

import pytest

TEXT = "le chat et le chien et le rat"

# ---------------------------------------------------------------------------
# P02.7 · word_frequencies
# ---------------------------------------------------------------------------


def test_word_frequencies_docstring_example(kata):
    m = kata("textstats")
    result = m.word_frequencies(TEXT, top=2)
    assert result == [("le", 3), ("et", 2)], (
        f"word_frequencies({TEXT!r}, top=2) : attendu [('le', 3), ('et', 2)], obtenu {result!r}"
    )


def test_word_frequencies_ties_are_alphabetical(kata):
    m = kata("textstats")
    result = m.word_frequencies(TEXT)
    expected = [("le", 3), ("et", 2), ("chat", 1), ("chien", 1), ("rat", 1)]
    assert result == expected, (
        f"sans top : attendu {expected}, obtenu {result!r} "
        "(à égalité de compte, ordre alphabétique des mots)"
    )


def test_word_frequencies_lowercase_and_accents(kata):
    m = kata("textstats")
    result = m.word_frequencies("Été, été ÉTÉ ! L'été.")
    assert result == [("été", 4), ("l", 1)], (
        f"attendu [('été', 4), ('l', 1)], obtenu {result!r} (les mots viennent de tokenize)"
    )


def test_word_frequencies_min_length(kata):
    m = kata("textstats")
    result = m.word_frequencies(TEXT, min_length=4)
    assert result == [("chat", 1), ("chien", 1)], (
        f"min_length=4 : attendu [('chat', 1), ('chien', 1)], obtenu {result!r}"
    )


def test_word_frequencies_matches_counter(kata):
    """The oracle: collections.Counter, sorted by (-count, word)."""
    m = kata("textstats")
    rng = random.Random(0)
    vocabulary = ["ia", "modèle", "données", "test", "git", "uv", "python"]
    text = " ".join(rng.choice(vocabulary) for _ in range(500))
    expected = sorted(Counter(text.split()).items(), key=lambda kv: (-kv[1], kv[0]))[:5]
    result = m.word_frequencies(text, top=5)
    assert result == expected, f"sur 500 mots aléatoires : attendu {expected}, obtenu {result!r}"


def test_word_frequencies_empty_text(kata):
    m = kata("textstats")
    result = m.word_frequencies("  ... !!! ")
    assert result == [], f"texte sans mot : attendu [], obtenu {result!r}"


@pytest.mark.parametrize(
    "kwargs", [{"top": 0}, {"top": -3}, {"min_length": 0}], ids=["top-0", "top-negative", "min-0"]
)
def test_word_frequencies_rejects_bad_arguments(kata, expect_error, kwargs):
    m = kata("textstats")
    expect_error(ValueError, lambda: m.word_frequencies(TEXT, **kwargs), f"arguments {kwargs}")


# ---------------------------------------------------------------------------
# P02.8 · build_parser and main
# ---------------------------------------------------------------------------


@pytest.fixture
def sample(tmp_path):
    path = tmp_path / "texte.txt"
    path.write_text("le chat et le chien et le rat\nLe rat dort.\n", encoding="utf-8")
    return path


def test_parser_defaults(kata, tmp_path):
    m = kata("textstats")
    args = m.build_parser().parse_args([str(tmp_path / "f.txt")])
    obtained = (args.top, args.min_length, args.json)
    assert obtained == (10, 1, False), (
        f"valeurs par défaut (top, min_length, json) : attendu (10, 1, False), obtenu {obtained}"
    )
    assert m.build_parser().prog == "textstats", (
        f"prog du parser : attendu 'textstats', obtenu {m.build_parser().prog!r}"
    )


def test_main_text_output(kata, sample, capsys):
    m = kata("textstats")
    code = m.main([str(sample), "--top", "2"])
    out = capsys.readouterr().out
    assert code == 0, f"code de sortie : attendu 0, obtenu {code!r}"
    assert out == "le\t4\net\t2\n", (
        f"sortie texte : attendu 'le\\t4\\net\\t2\\n' (« mot<TAB>compte » par ligne ; "
        f"à égalité, et avant rat), obtenu {out!r}"
    )


def test_main_json_output(kata, sample, capsys):
    m = kata("textstats")
    code = m.main([str(sample), "--top", "3", "--min-length", "3", "--json"])
    out = capsys.readouterr().out
    assert code == 0, f"code de sortie : attendu 0, obtenu {code!r}"
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        pytest.fail(f"--json : attendu du JSON valide, obtenu {out!r}", pytrace=False)
    expected = [
        {"word": "rat", "count": 2},
        {"word": "chat", "count": 1},
        {"word": "chien", "count": 1},
    ]
    assert data == expected, f"--json : attendu {expected}, obtenu {data!r}"


def test_main_missing_file(kata, tmp_path, capsys):
    m = kata("textstats")
    missing = tmp_path / "absent.txt"
    code = m.main([str(missing)])
    captured = capsys.readouterr()
    assert code == 1, f"fichier absent : attendu le code 1, obtenu {code!r}"
    assert f"error: file not found: {missing}" in captured.err, (
        f"fichier absent : attendu 'error: file not found: …' sur stderr, obtenu {captured.err!r}"
    )
    assert captured.out == "", (
        f"fichier absent : attendu une sortie standard vide, obtenu {captured.out!r}"
    )


def call_main(m, argv):
    """Call main; a SystemExit means that main let argparse end the program."""
    try:
        return m.main(argv)
    except SystemExit as exc:
        pytest.fail(
            f"arguments {argv} : attendu un code renvoyé par main (return), obtenu une "
            f"exception SystemExit({exc.code!r}) : argparse termine le programme, main doit "
            "l'en empêcher et renvoyer le code",
            pytrace=False,
        )


@pytest.mark.parametrize(
    "extra",
    [["--top", "abc"], ["--top", "0"], ["--min-length", "0"], ["--unknown"], []],
    ids=["top-not-int", "top-zero", "min-length-zero", "unknown-option", "no-file"],
)
def test_main_invalid_arguments_return_2(kata, sample, capsys, extra):
    m = kata("textstats")
    argv = extra if extra == [] else [str(sample), *extra]
    code = call_main(m, argv)
    err = capsys.readouterr().err
    assert code == 2, f"arguments {argv} : attendu le code 2, obtenu {code!r}"
    assert "usage:" in err, (
        f"arguments {argv} : attendu le message 'usage: …' sur stderr, obtenu {err!r}"
    )


def test_main_help_returns_0(kata, capsys):
    m = kata("textstats")
    code = call_main(m, ["--help"])
    out = capsys.readouterr().out
    assert code == 0, f"--help : attendu le code 0, obtenu {code!r}"
    assert "--min-length" in out, (
        f"--help : attendu l'aide de --min-length dans la sortie, obtenu {out!r}"
    )
