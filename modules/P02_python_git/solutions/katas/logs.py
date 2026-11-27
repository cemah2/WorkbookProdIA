"""P02 · A logger configured once: reference implementation."""

from __future__ import annotations

import logging
import sys
from typing import TextIO

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")  # Provided: the valid level names
FORMAT = "%(levelname)s %(name)s: %(message)s"  # Provided: the format of every line


def get_logger(name: str, level: str = "INFO", stream: TextIO | None = None) -> logging.Logger:
    """Return the logger ``name``, configured to write formatted lines to ``stream`` (P02.10).

    See the stub (katas/logs.py) for the full contract.
    """
    level_name = level.upper()
    if level_name not in LEVELS:
        raise ValueError(f"unknown log level {level!r}; expected one of {', '.join(LEVELS)}")
    logger = logging.getLogger(name)  # always the same object for the same name
    # Remove the handlers of a previous call: otherwise every message would be written twice.
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
        handler.close()
    handler = logging.StreamHandler(stream if stream is not None else sys.stderr)
    handler.setFormatter(logging.Formatter(FORMAT))
    logger.addHandler(handler)
    logger.setLevel(level_name)
    logger.propagate = False  # the root logger would print the message a second time
    return logger
