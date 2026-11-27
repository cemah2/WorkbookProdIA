"""Tests of P02.11 (modules/P02_python_git/katas/settings.py)."""

from pathlib import Path

import pytest


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("1", True),
        ("true", True),
        (" Yes ", True),
        ("ON", True),
        ("0", False),
        ("False", False),
        ("no", False),
        (" off", False),
    ],
)
def test_parse_bool_valid(kata, text, expected):
    m = kata("settings")
    result = m.parse_bool(text)
    assert result is expected, f"parse_bool({text!r}) : attendu {expected}, obtenu {result!r}"


@pytest.mark.parametrize("text", ["", "maybe", "2", "vrai"])
def test_parse_bool_invalid(kata, expect_error, text):
    m = kata("settings")
    expect_error(ValueError, lambda: m.parse_bool(text), f"parse_bool({text!r})")


def test_load_settings_defaults(kata):
    m = kata("settings")
    result = m.load_settings({})
    expected = m.Settings(Path("data"), 32, False, "INFO")
    assert result == expected, f"sans variable : attendu {expected}, obtenu {result!r}"


def test_load_settings_values(kata):
    m = kata("settings")
    env = {
        "TEXTSTATS_DATA_DIR": " /data/textes ",
        "TEXTSTATS_BATCH_SIZE": "64",
        "TEXTSTATS_DEBUG": "yes",
        "TEXTSTATS_LOG_LEVEL": "debug",
        "OTHER_VARIABLE": "ignored",
    }
    result = m.load_settings(env)
    expected = m.Settings(Path("/data/textes"), 64, True, "DEBUG")
    assert result == expected, f"attendu {expected}, obtenu {result!r}"


@pytest.mark.parametrize(
    ("variable", "value"),
    [
        ("TEXTSTATS_BATCH_SIZE", "abc"),
        ("TEXTSTATS_BATCH_SIZE", "0"),
        ("TEXTSTATS_DEBUG", "maybe"),
        ("TEXTSTATS_LOG_LEVEL", "VERBOSE"),
        ("TEXTSTATS_DATA_DIR", "  "),
    ],
)
def test_load_settings_invalid_value_names_the_variable(kata, variable, value):
    m = kata("settings")
    try:
        result = m.load_settings({variable: value})
    except ValueError as exc:
        assert variable in str(exc), (
            f"{variable}={value!r} : attendu un message qui contient {variable}, "
            f"obtenu {str(exc)!r}"
        )
        return
    pytest.fail(
        f"{variable}={value!r} : attendu une exception ValueError, obtenu le résultat {result!r}",
        pytrace=False,
    )


def test_load_settings_reads_os_environ_at_call_time(kata, monkeypatch):
    m = kata("settings")
    monkeypatch.setenv("TEXTSTATS_BATCH_SIZE", "128")
    result = m.load_settings()
    assert result.batch_size == 128, (
        f"env=None, TEXTSTATS_BATCH_SIZE=128 dans l'environnement : attendu batch_size=128, "
        f"obtenu {result.batch_size!r} (lis os.environ au moment de l'appel)"
    )
