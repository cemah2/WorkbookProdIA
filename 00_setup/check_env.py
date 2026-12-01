"""Check your environment for WorkbookProdIA (standard library only).

    python 00_setup/check_env.py

✅ fine · ⚠️ works but differs from the reference · ❌ must be fixed.
Each line says what to do when something is wrong.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
results: list[tuple[str, str, str]] = []


def report(status: str, label: str, detail: str) -> None:
    results.append((status, label, detail))
    print(f"{status} {label:<28} {detail}")


def check_python() -> None:
    v = sys.version_info
    version = f"{v.major}.{v.minor}.{v.micro}"
    if (v.major, v.minor) == (3, 13):
        report("✅", "Python", version)
    elif (v.major, v.minor) >= (3, 11):
        report("⚠️", "Python", f"{version} (référence : 3.13 ; `uv venv --python 3.13 .venv`)")
    else:
        report("❌", "Python", f"{version} : il faut 3.11 au minimum, 3.13 de préférence")
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    if in_venv:
        report("✅", "Environnement virtuel", sys.prefix)
    else:
        report("⚠️", "Environnement virtuel", "aucun : active-le (`source .venv/bin/activate`)")


def pinned_requirements() -> dict[str, str | None]:
    pins: dict[str, str | None] = {}
    path = ROOT / "requirements.txt"
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.\-]+)\s*(?:==\s*([^\s;]+))?.*", line)
        if match:
            pins[match.group(1)] = match.group(2)
    return pins


# Packages installed from another index than PyPI, before requirements.txt (P07, P08).
_CPU_INDEX = "--index-url https://download.pytorch.org/whl/cpu"
SPECIAL_INSTALL = {
    "torch": "`uv pip install torch=={version} " + _CPU_INDEX + "`",
    "torchvision": "`uv pip install torchvision=={version} " + _CPU_INDEX + "`",
}


def check_packages() -> None:
    for name, wanted in pinned_requirements().items():
        try:
            installed = metadata.version(name)
        except metadata.PackageNotFoundError:
            remedy = SPECIAL_INSTALL.get(name, "`uv pip install -r requirements.txt`")
            report("❌", name, "absent : " + remedy.format(version=wanted))
            continue
        # a local version label (2.11.0+cpu: the CPU build) is the same version
        if wanted is None or installed.split("+", 1)[0] == wanted:
            report("✅", name, installed)
        else:
            report("⚠️", name, f"{installed} (référence : {wanted})")


def check_tools() -> None:
    git = shutil.which("git")
    report("✅" if git else "❌", "git", git or "absent : `sudo apt install git`")
    uv = shutil.which("uv")
    report("✅" if uv else "⚠️", "uv", uv or "absent : installé au module P01")
    docker = shutil.which("docker")
    if docker is None:
        report("⚠️", "Docker", "absent : installé au module P03")
    else:
        ok = subprocess.run(["docker", "info"], capture_output=True, check=False).returncode == 0
        report(
            "✅" if ok else "⚠️",
            "Docker",
            docker if ok else "installé mais inaccessible (groupe docker ?)",
        )


def check_machine() -> None:
    report("✅", "Système", f"{platform.system()} {platform.release()} ({platform.machine()})")
    report("✅", "Cœurs logiques", str(os.cpu_count()))
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        flags_line = next(
            (line for line in cpuinfo.read_text().splitlines() if line.startswith("flags")), ""
        )
        flags = set(flags_line.split(":", 1)[-1].split())
        if "avx512f" in flags:
            vnni = "avx512_vnni" in flags
            report("✅", "AVX-512", "présent" + (" (avec VNNI)" if vnni else ""))
        else:
            report(
                "⚠️", "AVX-512", "absent : sur une VM Proxmox, mets le type de CPU sur `host` (P01)"
            )
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        total_kb = int(re.search(r"MemTotal:\s+(\d+)", meminfo.read_text()).group(1))
        report("✅", "Mémoire vive", f"{total_kb / 1024**2:.1f} Gio")
    usage = shutil.disk_usage(ROOT)
    status = "✅" if usage.free > 20 * 1024**3 else "⚠️"
    report(status, "Disque libre", f"{usage.free / 1024**3:.0f} Gio (20 Gio conseillés au minimum)")


def main() -> int:
    print("WorkbookProdIA : vérification de l'environnement\n")
    check_python()
    check_packages()
    check_tools()
    check_machine()
    errors = sum(1 for s, _, _ in results if s == "❌")
    warnings = sum(1 for s, _, _ in results if s == "⚠️")
    print(f"\n{errors} erreur(s), {warnings} avertissement(s).")
    if errors:
        print("Corrige les lignes ❌ avant de commencer (le détail est sur chaque ligne).")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
