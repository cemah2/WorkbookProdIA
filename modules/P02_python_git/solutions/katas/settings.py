"""P02 · Reading the configuration from environment variables: reference implementation."""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

LEVELS = ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL")  # Provided

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


@dataclass(frozen=True)
class Settings:
    """Provided: the settings of the textstats application (frozen: read-only)."""

    data_dir: Path
    batch_size: int
    debug: bool
    log_level: str


def parse_bool(value: str) -> bool:
    """Turn the text of an environment variable into a boolean (P02.11)."""
    text = value.strip().lower()
    if text in _TRUE:
        return True
    if text in _FALSE:
        return False
    raise ValueError(f"expected one of {sorted(_TRUE | _FALSE)}, got {value!r}")


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    """Build the ``Settings`` from environment variables (P02.11).

    See the stub (katas/settings.py) for the full contract.
    """
    if env is None:
        env = os.environ  # read now, not when the module was imported

    def get(name: str, default: str) -> str:
        return env.get(name, default).strip()

    data_dir = get("TEXTSTATS_DATA_DIR", "data")
    if not data_dir:
        raise ValueError("TEXTSTATS_DATA_DIR must not be empty")

    raw_batch = get("TEXTSTATS_BATCH_SIZE", "32")
    try:
        batch_size = int(raw_batch)
    except ValueError:
        batch_size = 0  # handled by the check just below
    if batch_size < 1:
        raise ValueError(f"TEXTSTATS_BATCH_SIZE must be an integer >= 1, got {raw_batch!r}")

    raw_debug = get("TEXTSTATS_DEBUG", "false")
    try:
        debug = parse_bool(raw_debug)
    except ValueError as exc:
        raise ValueError(f"TEXTSTATS_DEBUG: {exc}") from None

    log_level = get("TEXTSTATS_LOG_LEVEL", "INFO").upper()
    if log_level not in LEVELS:
        raise ValueError(
            f"TEXTSTATS_LOG_LEVEL must be one of {', '.join(LEVELS)}, got {log_level!r}"
        )

    return Settings(Path(data_dir), batch_size, debug, log_level)
