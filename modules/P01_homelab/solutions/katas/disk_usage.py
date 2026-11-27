"""P01 · Parsing the output of `df`: reference implementation."""

from __future__ import annotations

import subprocess


def parse_df(output: str) -> list[dict]:
    """Parse the output of ``df -P -B1`` into one dictionary per filesystem (P01.13).

    See the stub (katas/disk_usage.py) for the full contract.
    """
    lines = output.splitlines()
    if not lines or not lines[0].startswith("Filesystem"):
        raise ValueError("not the output of `df -P`: the first line must start with 'Filesystem'")
    entries = []
    for line in lines[1:]:
        if not line.strip():
            continue
        # maxsplit=5: the first five columns never contain spaces, the mount point may.
        filesystem, size, used, available, capacity, mountpoint = line.split(maxsplit=5)
        entries.append(
            {
                "filesystem": filesystem,
                "size": int(size),
                "used": int(used),
                "available": int(available),
                "use_percent": None if capacity == "-" else int(capacity.rstrip("%")),
                "mountpoint": mountpoint,
            }
        )
    return entries


def full_filesystems(entries: list[dict], threshold: int = 90) -> list[str]:
    """Mount points whose usage is at least ``threshold`` percent (P01.13).

    See the stub (katas/disk_usage.py) for the full contract.
    """
    if not 0 <= threshold <= 100:
        raise ValueError(f"threshold must be between 0 and 100, got {threshold}")
    return [
        e["mountpoint"]
        for e in entries
        if e["use_percent"] is not None and e["use_percent"] >= threshold
    ]


def run_df() -> str:
    """Provided: the output of ``df -P -B1`` on this machine (Linux: -B1 is a GNU df option)."""
    return subprocess.run(["df", "-P", "-B1"], capture_output=True, text=True, check=True).stdout
