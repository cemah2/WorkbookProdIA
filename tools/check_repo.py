"""Check the consistency of the workbook (generation tool, also run by the CI).

    python tools/check_repo.py              # every published module
    python tools/check_repo.py P00          # one module
    python tools/check_repo.py --no-pytest  # structure only (fast)

Checks (docs/BIBLE.md §8, §11, §13, §16, §18):
1. structure: the files of a module exist;
2. exercises: every ``### PNN.k — title`` of 02_exercices.md has a solution in 05_solutions.md,
   and hints in 04_indices.md unless it is an interview question (💼); numbering is 1..n;
3. katas: every stub has a reference with the same public functions, classes and parameters;
4. flashcards: header ``front;back;tags``, three fields, tags ``wpia::pNN::…``;
5. tests: the reference passes everything (``--impl=ref``) and every test fails on the stubs
   (``--impl=stubs``);
6. projects (§14): README.md, GRILLE.md, 04_indices.md and depart/ exist (solution/ for PJ1
   and PJ2); the grid totals 20 points; every milestone ``### JN · …`` of the README has its
   hints ``### JN — …``.
Exit code 0 when everything is fine, 1 otherwise.
"""

from __future__ import annotations

import argparse
import ast
import csv
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
from start_module import find_module, published_modules  # noqa: E402

REQUIRED_FILES = (
    "01_cours.md",
    "02_exercices.md",
    "03_lab.md",
    "04_indices.md",
    "05_solutions.md",
    "06_mes_reponses.md",
    "flashcards.csv",
)
REQUIRED_DIRS = ("katas", "tests", "solutions/katas")
HEADING = re.compile(r"^### (P\d{2})\.(\d+) — (.+)$", re.MULTILINE)
PROJECT_FILES = ("README.md", "GRILLE.md", "04_indices.md")
PROJECTS_WITH_SOLUTION = ("PJ1", "PJ2")
MILESTONE = re.compile(r"^### (J\d+) · ", re.MULTILINE)
MILESTONE_HINT = re.compile(r"^### (J\d+) — ", re.MULTILINE)


def exercise_headings(path: Path) -> dict[int, str]:
    """``{k: title}`` for every ``### PNN.k — title`` heading of a Markdown file."""
    if not path.is_file():
        return {}
    return {int(m.group(2)): m.group(3) for m in HEADING.finditer(path.read_text(encoding="utf-8"))}


def check_structure(module: Path) -> list[str]:
    problems = [
        f"fichier manquant : {name}" for name in REQUIRED_FILES if not (module / name).is_file()
    ]
    problems += [
        f"dossier manquant : {name}/" for name in REQUIRED_DIRS if not (module / name).is_dir()
    ]
    return problems


def check_exercises(module: Path) -> list[str]:
    code = module.name.split("_", 1)[0]
    problems: list[str] = []
    exercises = exercise_headings(module / "02_exercices.md")
    if not exercises:
        return ["02_exercices.md : aucun titre « ### PNN.k — titre »"]
    text = (module / "02_exercices.md").read_text(encoding="utf-8")
    for m in HEADING.finditer(text):
        if m.group(1) != code:
            problems.append(
                f"02_exercices.md : {m.group(1)}.{m.group(2)} n'est pas du module {code}"
            )
    numbers = sorted(exercises)
    if numbers != list(range(1, len(numbers) + 1)):
        problems.append(f"02_exercices.md : numérotation non continue {numbers}")
    hints = exercise_headings(module / "04_indices.md")
    solutions = exercise_headings(module / "05_solutions.md")
    for k, title in exercises.items():
        if k not in solutions:
            problems.append(f"05_solutions.md : pas de corrigé pour {code}.{k}")
        if "💼" not in title and k not in hints:
            problems.append(f"04_indices.md : pas d'indices pour {code}.{k}")
    for k in set(hints) | set(solutions):
        if k not in exercises:
            problems.append(f"{code}.{k} a des indices ou un corrigé mais pas d'énoncé")
    return problems


def public_api(path: Path) -> dict[str, list[str]]:
    """Public functions, classes and methods of a Python file, with their parameter names."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    api: dict[str, list[str]] = {}

    def params(node: ast.FunctionDef | ast.AsyncFunctionDef) -> list[str]:
        a = node.args
        names = [x.arg for x in a.posonlyargs + a.args + a.kwonlyargs]
        if a.vararg:
            names.append("*" + a.vararg.arg)
        if a.kwarg:
            names.append("**" + a.kwarg.arg)
        return names

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and not node.name.startswith(
            "_"
        ):
            api[node.name] = params(node)
        elif isinstance(node, ast.ClassDef) and not node.name.startswith("_"):
            api[node.name] = ["<class>"]
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) and (
                    not item.name.startswith("_") or item.name == "__init__"
                ):
                    api[f"{node.name}.{item.name}"] = params(item)
    return api


def check_katas(module: Path) -> list[str]:
    problems: list[str] = []
    katas = module / "katas"
    stubs = sorted(p for p in katas.iterdir() if p.is_file()) if katas.is_dir() else []
    for stub in stubs:
        ref = module / "solutions" / "katas" / stub.name
        if not ref.is_file():
            problems.append(f"katas/{stub.name} : pas de référence dans solutions/katas/")
            continue
        stem = stub.name.split(".", 1)[0]
        if not list((module / "tests").glob(f"test_{stem}*.py")):
            problems.append(f"katas/{stub.name} : aucun fichier tests/test_{stem}*.py")
        if stub.suffix != ".py":
            continue
        stub_api, ref_api = public_api(stub), public_api(ref)
        for name, params in stub_api.items():
            if name not in ref_api:
                problems.append(f"katas/{stub.name} : {name} absent de la référence")
            elif ref_api[name] != params:
                problems.append(
                    f"katas/{stub.name} : paramètres de {name} différents "
                    f"(stub {params}, référence {ref_api[name]})"
                )
    return problems


def check_flashcards(module: Path) -> list[str]:
    path = module / "flashcards.csv"
    if not path.is_file():
        return []
    code = module.name.split("_", 1)[0].lower()
    problems: list[str] = []
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f, delimiter=";"))
    if not rows or rows[0] != ["front", "back", "tags"]:
        return ["flashcards.csv : la première ligne doit être front;back;tags"]
    if len(rows) - 1 < 10:
        problems.append(f"flashcards.csv : {len(rows) - 1} cartes (10 au minimum)")
    for i, row in enumerate(rows[1:], start=2):
        if len(row) != 3 or not row[0].strip() or not row[1].strip():
            problems.append(f"flashcards.csv, ligne {i} : il faut trois champs non vides")
        elif not row[2].startswith(f"wpia::{code}::"):
            problems.append(f"flashcards.csv, ligne {i} : le tag doit commencer par wpia::{code}::")
    return problems


def grid_points(path: Path) -> float:
    """Sum of the "Points" column of every table of a grid (decimal comma accepted)."""
    total, column = 0.0, None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.startswith("|"):
            column = None
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if column is None:
            column = cells.index("Points") if "Points" in cells else -1
        elif column >= 0 and not set(cells[column]) <= set("-: "):
            total += float(cells[column].replace(",", "."))
    return total


def check_project(project: Path) -> list[str]:
    problems = [f"fichier manquant : {n}" for n in PROJECT_FILES if not (project / n).is_file()]
    needed = ["depart"] + (["solution"] if project.name[:3] in PROJECTS_WITH_SOLUTION else [])
    problems += [f"dossier manquant : {d}/" for d in needed if not (project / d).is_dir()]
    if problems:
        return problems
    total = grid_points(project / "GRILLE.md")
    if abs(total - 20) > 1e-9:
        problems.append(f"GRILLE.md : total de {total:g} points au lieu de 20")
    milestones = MILESTONE.findall((project / "README.md").read_text(encoding="utf-8"))
    hints = MILESTONE_HINT.findall((project / "04_indices.md").read_text(encoding="utf-8"))
    if milestones != hints:
        problems.append(f"jalons du README {milestones} ≠ indices {hints}")
    return problems


def published_projects() -> list[Path]:
    return sorted(p for p in (ROOT / "projets").glob("PJ*_*") if p.is_dir())


def run_pytest(targets: list[Path], impl: str) -> tuple[int, dict[str, str]]:
    """Run pytest; return (exit code, {test id: outcome})."""
    with tempfile.TemporaryDirectory() as tmp:
        xml_path = Path(tmp) / "report.xml"
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            f"--impl={impl}",
            f"--junitxml={xml_path}",
            *map(str, targets),
        ]
        proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
        outcomes: dict[str, str] = {}
        if xml_path.exists():
            for case in ET.parse(xml_path).getroot().iter("testcase"):
                test_id = f"{case.get('classname')}::{case.get('name')}"
                outcome = "passed"
                for child in case:
                    if child.tag in ("failure", "error", "skipped"):
                        outcome = child.tag
                outcomes[test_id] = outcome
        if proc.returncode not in (0, 1, 5):
            print(proc.stdout[-3000:], proc.stderr[-3000:], sep="\n")
        return proc.returncode, outcomes


def check_tests(modules: list[Path]) -> list[str]:
    targets = [m / "tests" for m in modules if (m / "tests").is_dir()]
    if not targets:
        return []
    problems: list[str] = []
    code, ref = run_pytest(targets, "ref")
    bad = [t for t, o in ref.items() if o in ("failure", "error")]
    if code not in (0, 5) or bad:
        problems.append(
            f"--impl=ref : {len(bad)} test(s) en échec (la référence doit tout réussir)"
        )
        problems += [f"    {t}" for t in bad[:20]]
    _, stubs = run_pytest(targets, "stubs")
    passing = [t for t, o in stubs.items() if o == "passed"]
    if passing:
        problems.append(
            f"--impl=stubs : {len(passing)} test(s) réussi(s) sur les stubs (ils ne testent rien)"
        )
        problems += [f"    {t}" for t in passing[:20]]
    skipped = sum(1 for o in ref.values() if o == "skipped")
    print(
        f"  pytest : référence {len(ref) - skipped} test(s) exécuté(s), {skipped} sauté(s) ; "
        f"stubs {len(stubs)} test(s)"
    )
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("modules", nargs="*", help="codes des modules (par défaut : tous)")
    parser.add_argument("--no-pytest", action="store_true", help="ne pas lancer pytest")
    args = parser.parse_args(argv)

    modules = [find_module(c) for c in args.modules] if args.modules else published_modules()
    problems: list[str] = []
    for module in modules:
        found = (
            check_structure(module)
            + check_exercises(module)
            + check_katas(module)
            + check_flashcards(module)
        )
        status = "✅" if not found else "❌"
        print(f"{status} {module.name}")
        problems += [f"{module.name} : {p}" for p in found]
    for project in [] if args.modules else published_projects():
        found = check_project(project)
        print(f"{'✅' if not found else '❌'} {project.name}")
        problems += [f"{project.name} : {p}" for p in found]
    if not args.no_pytest:
        problems += check_tests(modules)
        infra = ROOT / "tests"
        if infra.is_dir() and not args.modules:
            code, outcomes = run_pytest([infra], "learner")
            failed = [t for t, o in outcomes.items() if o in ("failure", "error")]
            print(f"  outillage : {len(outcomes)} test(s)")
            if code not in (0, 5) or failed:
                problems.append(f"tests/ (outillage) : {len(failed)} test(s) en échec")
                problems += [f"    {t}" for t in failed[:20]]
    if problems:
        print("\nProblèmes :")
        for p in problems:
            print(f"  - {p}")
        return 1
    print("\nAucun problème.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
