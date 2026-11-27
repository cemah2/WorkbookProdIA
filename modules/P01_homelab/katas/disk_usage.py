"""P01 · Parsing the output of `df` to watch the disks of a server.

Complete the functions in YOUR copy (mon_travail/P01_homelab/katas/disk_usage.py), then run:

    python -m pytest modules/P01_homelab -q -k disk
"""

from __future__ import annotations

import subprocess


def parse_df(output: str) -> list[dict]:
    """Parse the output of ``df -P -B1`` into one dictionary per filesystem (P01.13).

    ``df -P -B1`` prints a header line, then one line per filesystem with six columns
    separated by spaces: filesystem, size, used, available (all three in bytes, thanks to
    ``-B1``), capacity (a percentage such as ``31%``, or ``-`` when it cannot be computed)
    and mount point. The mount point is the LAST column and may contain spaces.

    Parameters
    ----------
    output : str
        The whole output of ``df -P -B1``, header included.

    Returns
    -------
    list of dict
        In the order of the lines, one dictionary per filesystem with the keys
        ``"filesystem"`` (str), ``"size"``, ``"used"``, ``"available"`` (int, bytes),
        ``"use_percent"`` (int, or ``None`` for ``-``) and ``"mountpoint"`` (str).
        Empty lines are ignored.

    Raises
    ------
    ValueError
        If the first line is not a ``df -P`` header (it must start with ``Filesystem``).

    Examples
    --------
    >>> out = "Filesystem 1-blocks Used Available Capacity Mounted on\\n"
    >>> out += "/dev/vda 1000 250 750 25% /\\n"
    >>> parse_df(out)[0]["use_percent"]
    25
    """
    raise NotImplementedError("P01.13")


def full_filesystems(entries: list[dict], threshold: int = 90) -> list[str]:
    """Mount points whose usage is at least ``threshold`` percent (P01.13).

    Parameters
    ----------
    entries : list of dict
        As returned by ``parse_df``.
    threshold : int, default 90
        A percentage between 0 and 100.

    Returns
    -------
    list of str
        The ``"mountpoint"`` of every entry with ``use_percent >= threshold``, in the
        order of ``entries``. Entries whose ``use_percent`` is ``None`` are skipped.

    Raises
    ------
    ValueError
        If ``threshold`` is not between 0 and 100.
    """
    raise NotImplementedError("P01.13")


def run_df() -> str:
    """Provided: the output of ``df -P -B1`` on this machine (Linux: -B1 is a GNU df option)."""
    return subprocess.run(["df", "-P", "-B1"], capture_output=True, text=True, check=True).stdout
