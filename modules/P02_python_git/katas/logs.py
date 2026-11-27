"""P02 · A logger configured once, the professional replacement for print().

Complete the function in YOUR copy (mon_travail/P02_python_git/katas/logs.py), then run:

    python -m pytest modules/P02_python_git/tests/test_logs.py -q
"""

from __future__ import annotations

import logging
import sys  # noqa: F401 (you will need it)
from typing import TextIO

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")  # Provided: the valid level names
FORMAT = "%(levelname)s %(name)s: %(message)s"  # Provided: the format of every line


def get_logger(name: str, level: str = "INFO", stream: TextIO | None = None) -> logging.Logger:
    """Return the logger ``name``, configured to write formatted lines to ``stream`` (P02.10).

    Every message becomes one line in the format ``FORMAT``, for instance
    ``WARNING textstats: file is empty``.

    Parameters
    ----------
    name : str
        Name of the logger (usually the name of the module or of the application).
    level : str, default "INFO"
        Minimum level of the messages written: one of ``LEVELS``, in any case
        (``"debug"`` is accepted). Messages below this level are ignored.
    stream : file-like object, optional
        Where to write (anything with a ``write`` method). ``None``: ``sys.stderr``.

    Returns
    -------
    logging.Logger
        The logger, with EXACTLY ONE handler, writing to ``stream`` with ``FORMAT``.
        Calling ``get_logger`` again with the same name reconfigures that logger (new
        level, new stream) and it still has exactly one handler: a message is never
        written twice. Its messages are not passed on to the parent loggers
        (``logger.propagate = False``).

    Raises
    ------
    ValueError
        If ``level`` is not one of ``LEVELS`` (whatever the case).

    Examples
    --------
    >>> import io
    >>> buffer = io.StringIO()
    >>> log = get_logger("demo", level="info", stream=buffer)
    >>> log.debug("hidden"); log.info("loaded %d files", 3)
    >>> buffer.getvalue()
    'INFO demo: loaded 3 files\\n'
    """
    raise NotImplementedError("P02.10")
