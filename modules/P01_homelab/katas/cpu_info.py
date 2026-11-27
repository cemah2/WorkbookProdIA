"""P01 · Reading what the CPU of a (virtual) machine can do, from /proc/cpuinfo.

Complete the functions in YOUR copy (mon_travail/P01_homelab/katas/cpu_info.py), then run:

    python -m pytest modules/P01_homelab -q -k cpu
"""

from __future__ import annotations

from pathlib import Path


def cpu_flags(cpuinfo: str) -> set[str]:
    """Return the instruction-set flags of the first processor described in ``cpuinfo`` (P01.12).

    ``cpuinfo`` is the text of ``/proc/cpuinfo`` on an x86 Linux machine. It describes each
    logical processor in a block of ``key<TABs>: value`` lines; one of them is the ``flags``
    line, a space-separated list such as ``fpu vme ... sse4_2 avx avx2 avx512f ...``.

    Parameters
    ----------
    cpuinfo : str
        The whole content of ``/proc/cpuinfo``.

    Returns
    -------
    set of str
        The flags of the FIRST ``flags`` line, without surrounding whitespace.

    Raises
    ------
    ValueError
        If there is no ``flags`` line (for instance an ARM machine, which says ``Features``).

    Examples
    --------
    >>> sorted(cpu_flags("processor\\t: 0\\nflags\\t\\t: sse2 avx2 fpu\\n"))
    ['avx2', 'fpu', 'sse2']
    """
    raise NotImplementedError("P01.12")


def x86_64_level(flags: set[str]) -> int:
    """Return the x86-64 microarchitecture level (1 to 4) that these flags support (P01.12).

    The levels are cumulative: a CPU is level 2 if it has every flag of level 2,
    level 3 if it has every flag of levels 2 and 3, level 4 if it has every flag of
    levels 2, 3 and 4. Any x86-64 CPU is at least level 1. The flags required, with
    their names in ``/proc/cpuinfo``, are given in ``LEVEL_FLAGS`` below.

    Parameters
    ----------
    flags : set of str
        Flags as returned by ``cpu_flags``.

    Returns
    -------
    int
        1, 2, 3 or 4.

    Examples
    --------
    >>> x86_64_level(LEVEL_FLAGS[2])
    2
    >>> x86_64_level(LEVEL_FLAGS[2] | LEVEL_FLAGS[3] | {"avx512f"})  # incomplete level 4
    3
    """
    raise NotImplementedError("P01.12")


# Provided: the flags required by each level, as named in /proc/cpuinfo.
LEVEL_FLAGS: dict[int, set[str]] = {
    2: {"cx16", "lahf_lm", "popcnt", "pni", "sse4_1", "sse4_2", "ssse3"},
    3: {"avx", "avx2", "bmi1", "bmi2", "f16c", "fma", "abm", "movbe", "xsave"},
    4: {"avx512f", "avx512bw", "avx512cd", "avx512dq", "avx512vl"},
}


def read_local_cpuinfo() -> str:
    """Provided: the content of /proc/cpuinfo on this machine (Linux only)."""
    return Path("/proc/cpuinfo").read_text(encoding="utf-8")
