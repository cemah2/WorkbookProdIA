"""Start a module: copy what you will edit into mon_travail/, never overwriting your work.

Usage (from the root of the repository):

    python tools/start_module.py P00        # start module P00 (also accepts p0, 0, P00_mode_emploi)
    python tools/start_module.py --list     # list the published modules
    python tools/start_module.py --init     # only create your tracking files (mon_travail/suivi/)

What is copied for module P07 (only what exists):

    modules/P07_*/katas/*              -> mon_travail/P07_*/katas/
    modules/P07_*/06_mes_reponses.md   -> mon_travail/P07_*/06_mes_reponses.md
    modules/P07_*/lab/depart/**        -> mon_travail/P07_*/lab/

A file that already exists in mon_travail/ is NEVER overwritten: it is kept and reported.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODULES = ROOT / "modules"
WORK = ROOT / "mon_travail"
TRACKING_TEMPLATES = ("journal.md", "tableau_de_bord.md")


def published_modules(modules_dir: Path = MODULES) -> list[Path]:
    """Module folders ``PNN_name``, sorted by number."""
    if not modules_dir.is_dir():
        return []
    found = [p for p in modules_dir.iterdir() if p.is_dir() and re.fullmatch(r"P\d{2}_\w+", p.name)]
    return sorted(found, key=lambda p: p.name)


def normalize_code(text: str) -> str:
    """``'p7'``, ``'7'``, ``'P07'``, ``'P07_pytorch_capot'`` -> ``'P07'``."""
    match = re.fullmatch(r"[Pp]?(\d{1,2})(_\w*)?", text.strip())
    if match is None:
        raise ValueError(f"module inconnu : {text!r} (exemples : P00, P07, 7)")
    return f"P{int(match.group(1)):02d}"


def find_module(code: str, modules_dir: Path = MODULES) -> Path:
    code = normalize_code(code)
    for module in published_modules(modules_dir):
        if module.name.split("_", 1)[0] == code:
            return module
    names = ", ".join(m.name for m in published_modules(modules_dir)) or "aucun"
    raise FileNotFoundError(f"le module {code} n'est pas encore publié (modules publiés : {names})")


def copy_new(src: Path, dst: Path) -> tuple[str, Path]:
    """Copy ``src`` to ``dst`` unless ``dst`` exists. Return ('created' | 'kept', dst)."""
    if dst.exists():
        return "kept", dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return "created", dst


def files_to_copy(module: Path, work: Path) -> list[tuple[Path, Path]]:
    """The (source, destination) pairs for a module."""
    target = work / module.name
    pairs: list[tuple[Path, Path]] = []
    katas = module / "katas"
    if katas.is_dir():
        for src in sorted(p for p in katas.iterdir() if p.is_file()):
            pairs.append((src, target / "katas" / src.name))
    answers = module / "06_mes_reponses.md"
    if answers.is_file():
        pairs.append((answers, target / answers.name))
    lab = module / "lab" / "depart"
    if lab.is_dir():
        for src in sorted(p for p in lab.rglob("*") if p.is_file()):
            if "__pycache__" in src.parts:
                continue
            pairs.append((src, target / "lab" / src.relative_to(lab)))
    return pairs


def init_tracking(root: Path = ROOT) -> list[tuple[str, Path]]:
    """Copy the tracking templates of suivi/ into mon_travail/suivi/ (never overwriting)."""
    results = []
    for name in TRACKING_TEMPLATES:
        src = root / "suivi" / name
        if src.is_file():
            results.append(copy_new(src, root / "mon_travail" / "suivi" / name))
    return results


def start(code: str, root: Path = ROOT) -> list[tuple[str, Path]]:
    module = find_module(code, root / "modules")
    results = init_tracking(root)
    for src, dst in files_to_copy(module, root / "mon_travail"):
        results.append(copy_new(src, dst))
    return results


def _print_results(results: list[tuple[str, Path]], root: Path) -> None:
    for status, path in results:
        rel = path.relative_to(root)
        if status == "created":
            print(f"  ✅ créé      {rel}")
        else:
            print(f"  🔒 conservé  {rel} (déjà présent : ton travail n'est jamais écrasé)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("module", nargs="?", help="code du module, par exemple P00 ou P07")
    parser.add_argument("--list", action="store_true", help="lister les modules publiés")
    parser.add_argument("--init", action="store_true", help="créer seulement mon_travail/suivi/")
    args = parser.parse_args(argv)

    if args.list:
        modules = published_modules()
        print("Modules publiés :" if modules else "Aucun module publié pour l'instant.")
        for module in modules:
            started = "▶ commencé" if (WORK / module.name).exists() else ""
            print(f"  {module.name:<35} {started}")
        return 0

    if args.init:
        print("Fichiers de suivi :")
        _print_results(init_tracking(), ROOT)
        return 0

    if not args.module:
        parser.print_help()
        return 2

    try:
        module = find_module(args.module)
        results = start(args.module)
    except (ValueError, FileNotFoundError) as err:
        print(f"❌ {err}", file=sys.stderr)
        return 1

    code = module.name.split("_", 1)[0]
    print(f"Module {module.name} : copie dans mon_travail/")
    _print_results(results, ROOT)
    print(
        "\nEnsuite :\n"
        f"  1. Lis modules/{module.name}/01_cours.md (sur GitHub, les schémas s'affichent).\n"
        f"  2. Fais les exercices de modules/{module.name}/02_exercices.md ;\n"
        f"     tes réponses écrites vont dans mon_travail/{module.name}/06_mes_reponses.md,\n"
        f"     ton code dans mon_travail/{module.name}/katas/.\n"
        f"  3. Teste ton code : python -m pytest modules/{module.name} -q\n"
        f"  4. Note ta séance dans mon_travail/suivi/journal.md et coche {code} "
        "dans mon_travail/suivi/tableau_de_bord.md."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
