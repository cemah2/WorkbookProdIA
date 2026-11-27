"""Tests of P02.10 (modules/P02_python_git/katas/logs.py)."""

import io
import itertools
import logging

import pytest

_counter = itertools.count()


@pytest.fixture
def name():
    """A new logger name for each test: the logging module keeps loggers for the whole run."""
    return f"wpia_p02_test_logger_{next(_counter)}"


def test_get_logger_formats_lines(kata, name):
    m = kata("logs")
    buffer = io.StringIO()
    log = m.get_logger(name, stream=buffer)
    log.info("loaded %d files", 3)
    log.warning("file is empty")
    expected = f"INFO {name}: loaded 3 files\nWARNING {name}: file is empty\n"
    assert buffer.getvalue() == expected, f"attendu {expected!r}, obtenu {buffer.getvalue()!r}"


def test_get_logger_level_filters_messages(kata, name):
    m = kata("logs")
    buffer = io.StringIO()
    log = m.get_logger(name, level="warning", stream=buffer)
    log.debug("d")
    log.info("i")
    log.error("e")
    expected = f"ERROR {name}: e\n"
    assert buffer.getvalue() == expected, (
        f"niveau WARNING : attendu seulement {expected!r}, obtenu {buffer.getvalue()!r}"
    )


def test_get_logger_twice_has_one_handler(kata, name):
    m = kata("logs")
    first, second = io.StringIO(), io.StringIO()
    m.get_logger(name, stream=first)
    log = m.get_logger(name, level="DEBUG", stream=second)
    log.debug("once")
    assert len(log.handlers) == 1, (
        f"après deux appels : attendu exactement 1 handler, obtenu {len(log.handlers)}"
    )
    assert second.getvalue() == f"DEBUG {name}: once\n", (
        f"deuxième configuration : attendu le message une seule fois dans le nouveau flux, "
        f"obtenu {second.getvalue()!r}"
    )
    assert first.getvalue() == "", (
        f"l'ancien flux ne doit plus rien recevoir, il contient {first.getvalue()!r}"
    )


def test_get_logger_does_not_propagate(kata, name):
    m = kata("logs")
    log = m.get_logger(name, stream=io.StringIO())
    assert log.propagate is False, f"attendu propagate = False, obtenu {log.propagate!r}"


def test_get_logger_default_stream_is_stderr(kata, name, capsys):
    m = kata("logs")
    m.get_logger(name).error("to stderr")
    captured = capsys.readouterr()
    assert captured.err == f"ERROR {name}: to stderr\n", (
        f"sans stream : attendu la ligne sur stderr, obtenu stderr={captured.err!r}, "
        f"stdout={captured.out!r}"
    )


@pytest.mark.parametrize("level", ["VERBOSE", "", "warn"])
def test_get_logger_rejects_unknown_level(kata, expect_error, name, level):
    m = kata("logs")
    expect_error(ValueError, lambda: m.get_logger(name, level=level), f"niveau {level!r}")


def test_get_logger_returns_the_standard_logger(kata, name):
    """get_logger must configure logging.getLogger(name), not create an isolated object."""
    m = kata("logs")
    log = m.get_logger(name, stream=io.StringIO())
    assert log is logging.getLogger(name), (
        "attendu le logger de logging.getLogger(name), obtenu un autre objet"
    )
