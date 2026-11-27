"""P02 · Reading the configuration of an application from environment variables.

Complete the functions in YOUR copy (mon_travail/P02_python_git/katas/settings.py), then run:

    python -m pytest modules/P02_python_git/tests/test_settings.py -q
"""

from __future__ import annotations

import os  # noqa: F401 (you will need it)
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")  # Provided


@dataclass(frozen=True)
class Settings:
    """Provided: the settings of the textstats application (frozen: read-only)."""

    data_dir: Path
    batch_size: int
    debug: bool
    log_level: str


def parse_bool(value: str) -> bool:
    """Turn the text of an environment variable into a boolean (P02.11).

    ``"1"``, ``"true"``, ``"yes"``, ``"on"`` give ``True``; ``"0"``, ``"false"``, ``"no"``,
    ``"off"`` give ``False``. Case and surrounding spaces are ignored (``" True "`` is ``True``).

    Raises
    ------
    ValueError
        For any other text (``""``, ``"maybe"``, ``"2"``...).
    """
    raise NotImplementedError("P02.11")


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build the ``Settings`` from environment variables (P02.11).

    ``env`` is the mapping of the variables (``None``: ``os.environ``, read at CALL time).

    | Variable              | Field      | Default    | Rule                                   |
    |-----------------------|------------|------------|----------------------------------------|
    | TEXTSTATS_DATA_DIR    | data_dir   | "data"     | any non-empty text, turned into a Path |
    | TEXTSTATS_BATCH_SIZE  | batch_size | 32         | an integer >= 1                        |
    | TEXTSTATS_DEBUG       | debug      | False      | read with ``parse_bool``               |
    | TEXTSTATS_LOG_LEVEL   | log_level  | "INFO"     | one of LEVELS, any case; stored upper  |

    A variable that is absent gets its default. Surrounding spaces are ignored.

    Raises
    ------
    ValueError
        If a variable is present but invalid. The message must contain the NAME of the
        variable (for instance ``"TEXTSTATS_BATCH_SIZE must be an integer >= 1, got 'abc'"``),
        so that the person who launched the program knows what to fix.

    Examples
    --------
    >>> load_settings({"TEXTSTATS_BATCH_SIZE": "64", "TEXTSTATS_DEBUG": "yes"})
    Settings(data_dir=PosixPath('data'), batch_size=64, debug=True, log_level='INFO')
    """
    raise NotImplementedError("P02.11")
