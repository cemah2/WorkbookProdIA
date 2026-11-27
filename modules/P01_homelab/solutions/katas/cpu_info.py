"""P01 · Reading what the CPU of a (virtual) machine can do: reference implementation."""

from __future__ import annotations

from pathlib import Path


def cpu_flags(cpuinfo: str) -> set[str]:
    """Return the instruction-set flags of the first processor described in ``cpuinfo`` (P01.12).

    See the stub (katas/cpu_info.py) for the full contract.
    """
    for line in cpuinfo.splitlines():
        key, sep, value = line.partition(":")
        # The key is padded with tabs ("flags\t\t"): strip it before comparing.
        if sep and key.strip() == "flags":
            return set(value.split())
    raise ValueError("no 'flags' line in this cpuinfo (not an x86 Linux machine?)")


def x86_64_level(flags: set[str]) -> int:
    """Return the x86-64 microarchitecture level (1 to 4) that these flags support (P01.12).

    See the stub (katas/cpu_info.py) for the full contract.
    """
    level = 1
    for candidate in (2, 3, 4):
        # Levels are cumulative: stop at the first level whose flags are not all present.
        if not LEVEL_FLAGS[candidate] <= flags:
            break
        level = candidate
    return level


# Provided: the flags required by each level, as named in /proc/cpuinfo.
LEVEL_FLAGS: dict[int, set[str]] = {
    2: {"cx16", "lahf_lm", "popcnt", "pni", "sse4_1", "sse4_2", "ssse3"},
    3: {"avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "abm", "movbe", "xsave"},
    4: {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"},
}


def read_local_cpuinfo() -> str:
    """Provided: the content of /proc/cpuinfo on this machine (Linux only)."""
    return Path("/proc/cpuinfo").read_text(encoding="utf-8")
