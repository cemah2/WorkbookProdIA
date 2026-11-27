"""Tests of P01.12 (modules/P01_homelab/katas/cpu_info.py)."""

import platform
import re
import subprocess
from pathlib import Path

import pytest

# A shortened /proc/cpuinfo with two processors (the flags of the second one differ on purpose).
CPUINFO_TWO_CPUS = """processor\t: 0
vendor_id\t: GenuineIntel
model name\t: Intel(R) Xeon(R) E-2378G CPU @ 2.80GHz
flags\t\t: fpu vme sse2 ssse3 sse4_1 sse4_2 avx avx2
bugs\t\t: spectre_v1

processor\t: 1
vendor_id\t: GenuineIntel
flags\t\t: fpu sse2
"""

# The flags line of a VM with the Proxmox default CPU type (x86-64-v2-AES), shortened.
FLAGS_V2_AES = (
    "fpu de pse tsc msr pae mce cx8 apic sep mtrr pge mca cmov pat pse36 clflush mmx fxsr "
    "sse sse2 syscall nx lm rep_good nopl cpuid pni pclmulqdq ssse3 cx16 sse4_1 sse4_2 "
    "x2apic popcnt aes hypervisor lahf_lm"
)


def test_cpu_flags_reads_the_first_processor(kata):
    m = kata("cpu_info")
    result = m.cpu_flags(CPUINFO_TWO_CPUS)
    expected = {"fpu", "vme", "sse2", "ssse3", "sse4_1", "sse4_2", "avx", "avx2"}
    assert result == expected, (
        f"attendu les 8 flags du premier processeur {sorted(expected)}, obtenu {result!r}"
    )


def test_cpu_flags_ignores_other_keys_containing_flags(kata):
    m = kata("cpu_info")
    text = "vmx flags\t: vnmi preemption_timer\nflags\t\t: sse2 avx\n"
    result = m.cpu_flags(text)
    assert result == {"sse2", "avx"}, (
        f"attendu {{'sse2', 'avx'}} (la clé doit être exactement « flags »), obtenu {result!r}"
    )


def test_cpu_flags_without_flags_line_raises_value_error(kata, expect_error):
    m = kata("cpu_info")
    arm = "processor\t: 0\nFeatures\t: fp asimd evtstrm aes\nCPU architecture: 8\n"
    expect_error(ValueError, lambda: m.cpu_flags(arm), "cpuinfo sans ligne flags (ARM)")


@pytest.mark.parametrize(
    ("levels", "expected"),
    [
        pytest.param([], 1, id="nothing-level-1"),
        pytest.param([2], 2, id="level-2"),
        pytest.param([2, 3], 3, id="level-3"),
        pytest.param([2, 3, 4], 4, id="level-4"),
        pytest.param([3, 4], 1, id="levels-are-cumulative"),
    ],
)
def test_x86_64_level_from_level_flags(kata, levels, expected):
    m = kata("cpu_info")
    flags = {"fpu", "sse2"}
    for level in levels:
        flags |= m.LEVEL_FLAGS[level]
    result = m.x86_64_level(flags)
    assert result == expected, (
        f"avec les flags des niveaux {levels} : attendu le niveau {expected}, obtenu {result}"
    )


def test_x86_64_level_of_proxmox_default_cpu_type(kata):
    m = kata("cpu_info")
    result = m.x86_64_level(set(FLAGS_V2_AES.split()))
    assert result == 2, f"type de CPU x86-64-v2-AES : attendu le niveau 2, obtenu {result}"


def glibc_level() -> int | None:
    """The highest x86-64 level that the C library (glibc) of this machine reports as supported."""
    loader = Path("/lib64/ld-linux-x86-64.so.2")
    if platform.machine() != "x86_64" or not loader.exists():
        return None
    out = subprocess.run(
        [str(loader), "--help"], capture_output=True, text=True, check=False
    ).stdout
    levels = [int(n) for n in re.findall(r"x86-64-v(\d) \(supported", out)]
    return max(levels, default=1) if "glibc-hwcaps" in out else None


def test_this_machine_agrees_with_glibc(kata):
    """The oracle: glibc (`ld.so --help`) computes the same level from the CPU itself."""
    expected = glibc_level()
    if expected is None or not Path("/proc/cpuinfo").exists():
        pytest.skip("pas de /proc/cpuinfo ou de glibc récente (x86-64 Linux seulement)")
    m = kata("cpu_info")
    result = m.x86_64_level(m.cpu_flags(m.read_local_cpuinfo()))
    assert result == expected, (
        f"sur cette machine : attendu le niveau {expected} (selon glibc), obtenu {result}"
    )
