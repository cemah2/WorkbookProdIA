"""Tests of the workbook tooling: tools/start_module.py, tools/check_repo.py and conftest.py."""

import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import check_repo  # noqa: E402
import start_module  # noqa: E402

# ---------------------------------------------------------------------------
# start_module.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [("P00", "P00"), ("p0", "P00"), ("7", "P07"), ("P07_pytorch_capot", "P07"), ("p24", "P24")],
)
def test_normalize_code(text, expected):
    assert start_module.normalize_code(text) == expected


@pytest.mark.parametrize("text", ["", "PJ1", "module", "P100"])
def test_normalize_code_rejects_garbage(text):
    with pytest.raises(ValueError):
        start_module.normalize_code(text)


def make_fake_repo(root: Path) -> Path:
    """A minimal repository with one module and the tracking templates."""
    module = root / "modules" / "P42_demo"
    (module / "katas").mkdir(parents=True)
    (module / "katas" / "demo.py").write_text("def f():\n    raise NotImplementedError('P42.1')\n")
    (module / "katas" / "backup.sh").write_text("#!/usr/bin/env bash\necho buggy\n")
    (module / "06_mes_reponses.md").write_text("# P42 · Mes réponses\n")
    (module / "lab" / "depart" / "sub").mkdir(parents=True)
    (module / "lab" / "depart" / "sub" / "config.yaml").write_text("seed: 0\n")
    (root / "suivi").mkdir()
    (root / "suivi" / "journal.md").write_text("# journal\n")
    (root / "suivi" / "tableau_de_bord.md").write_text("# tableau\n")
    return module


def test_start_copies_everything_once(tmp_path):
    make_fake_repo(tmp_path)
    results = start_module.start("42", root=tmp_path)
    created = {p.relative_to(tmp_path).as_posix() for status, p in results if status == "created"}
    assert created == {
        "mon_travail/suivi/journal.md",
        "mon_travail/suivi/tableau_de_bord.md",
        "mon_travail/P42_demo/katas/demo.py",
        "mon_travail/P42_demo/katas/backup.sh",
        "mon_travail/P42_demo/06_mes_reponses.md",
        "mon_travail/P42_demo/lab/sub/config.yaml",
    }


def test_start_never_overwrites_learner_work(tmp_path):
    make_fake_repo(tmp_path)
    start_module.start("P42", root=tmp_path)
    mine = tmp_path / "mon_travail" / "P42_demo" / "katas" / "demo.py"
    mine.write_text("def f():\n    return 42\n")
    results = start_module.start("P42", root=tmp_path)
    assert all(status == "kept" for status, _ in results)
    assert mine.read_text() == "def f():\n    return 42\n"


def test_find_module_unknown_code(tmp_path):
    make_fake_repo(tmp_path)
    with pytest.raises(FileNotFoundError):
        start_module.find_module("P43", tmp_path / "modules")


def test_published_modules_lists_p00():
    names = [m.name for m in start_module.published_modules()]
    assert "P00_mode_emploi" in names


# ---------------------------------------------------------------------------
# check_repo.py
# ---------------------------------------------------------------------------


def test_public_api_reads_functions_classes_and_methods(tmp_path):
    path = tmp_path / "k.py"
    path.write_text(
        textwrap.dedent(
            """
            def f(a, b=1, *args, c, **kw): ...
            def _private(x): ...
            class Model:
                def __init__(self, n): ...
                def fit(self, X, y=None): ...
                def _helper(self): ...
            """
        )
    )
    api = check_repo.public_api(path)
    assert api == {
        "f": ["a", "b", "c", "*args", "**kw"],
        "Model": ["<class>"],
        "Model.__init__": ["self", "n"],
        "Model.fit": ["self", "X", "y"],
    }


def test_exercise_headings(tmp_path):
    path = tmp_path / "ex.md"
    path.write_text(
        "# titre\n### P42.1 — Premier 🧠\ntexte\n### P42.2 — Second 💼\n#### P42.3 — pas un titre\n"
    )
    assert check_repo.exercise_headings(path) == {1: "Premier 🧠", 2: "Second 💼"}


def test_check_repo_structure_of_p00_is_clean():
    module = ROOT / "modules" / "P00_mode_emploi"
    problems = (
        check_repo.check_structure(module)
        + check_repo.check_exercises(module)
        + check_repo.check_katas(module)
        + check_repo.check_flashcards(module)
    )
    assert problems == []


# ---------------------------------------------------------------------------
# conftest.py: ⏳ for NotImplementedError in learner mode, 📂 for a missing copy
# ---------------------------------------------------------------------------


def test_learner_mode_reports_todo_and_missing(tmp_path):
    """Run pytest on a fake repository that uses the real conftest.py."""
    (tmp_path / "conftest.py").write_text((ROOT / "conftest.py").read_text())
    module = tmp_path / "modules" / "P42_demo"
    (module / "tests").mkdir(parents=True)
    (module / "tests" / "test_demo.py").write_text(
        "def test_f(kata):\n    assert kata('demo').f() == 42\n"
        "def test_g(kata):\n    assert kata('other').g() == 1\n"
        "def test_script(kata_file):\n    assert kata_file('run.sh').read_text() == 'echo ok\\n'\n"
    )
    work = tmp_path / "mon_travail" / "P42_demo" / "katas"
    work.mkdir(parents=True)
    (work / "demo.py").write_text("def f():\n    raise NotImplementedError('P42.1')\n")
    (work / "run.sh").write_text("echo ok\n")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "modules"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert "⏳ à faire : P42.1 (1 test)" in proc.stdout
    assert "📂 1 sans copie" in proc.stdout
    assert "✅ 1 réussi(s)" in proc.stdout


def test_check_project_of_pj1_is_clean():
    assert check_repo.check_project(ROOT / "projets" / "PJ1_maintenance") == []


def test_check_project_reports_grid_and_hints(tmp_path):
    project = tmp_path / "PJ1_demo"
    (project / "depart").mkdir(parents=True)
    (project / "solution").mkdir()
    (project / "README.md").write_text("### J1 · Data (1 h)\n\n### J2 · Model (2 h)\n")
    (project / "04_indices.md").write_text("### J1 — Data\n")
    (project / "GRILLE.md").write_text(
        "| Critère | Points | Ce qu'on vérifie |\n|---|---|---|\n| a | 1,5 | x |\n| b | 18 | y |\n"
    )
    problems = check_repo.check_project(project)
    assert any("19.5" in p for p in problems), problems
    assert any("J2" in p for p in problems), problems


def test_expect_error_reports_a_wrong_exception(expect_error):
    def wrong_exception():
        raise IndexError("step must be positive")

    expected = "attendu une exception ValueError, obtenu IndexError"
    with pytest.raises(pytest.fail.Exception, match=expected):
        expect_error(ValueError, wrong_exception, "un pas négatif")


def test_expect_error_lets_not_implemented_through(expect_error):
    def not_written_yet():
        raise NotImplementedError("P00.1")

    with pytest.raises(NotImplementedError):
        expect_error(ValueError, not_written_yet, "un kata pas encore écrit")


CPP_KATA = """\
#include <stdexcept>
#include <pybind11/pybind11.h>
int twice(int x) { throw std::logic_error("not implemented: P42.2"); }
PYBIND11_MODULE(demo_cpp, m) { m.def("twice", &twice); }
"""


@pytest.mark.skipif(
    shutil.which("c++") is None and shutil.which("g++") is None, reason="no C++ compiler"
)
def test_cpp_kata_reports_todo_and_compiler_errors(tmp_path):
    """A C++ stub shows ⏳, a function not yet exposed too, a compiler error shows ❌."""
    pytest.importorskip("pybind11")
    (tmp_path / "conftest.py").write_text((ROOT / "conftest.py").read_text())
    module = tmp_path / "modules" / "P42_demo"
    (module / "tests").mkdir(parents=True)
    (module / "tests" / "test_demo_cpp.py").write_text(
        "def test_twice(cpp_kata):\n    assert cpp_kata('demo_cpp.cpp', 'P42.2').twice(2) == 4\n"
        "def test_half(cpp_kata):\n    assert cpp_kata('demo_cpp.cpp', 'P42.2').half(4) == 2\n"
        "def test_broken(cpp_kata):\n    cpp_kata('broken.cpp', 'P42.3')\n"
    )
    work = tmp_path / "mon_travail" / "P42_demo" / "katas"
    work.mkdir(parents=True)
    (work / "demo_cpp.cpp").write_text(CPP_KATA)
    (work / "broken.cpp").write_text("int f() { return undefined_name; }\n")
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "modules"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert "⏳ à faire : P42.2 (2 tests)" in proc.stdout, proc.stdout + proc.stderr
    assert "compilation de mon_travail/P42_demo/katas/broken.cpp" in proc.stdout, proc.stdout
    assert "undefined_name" in proc.stdout, proc.stdout
    assert "❌ 1 à corriger" in proc.stdout, proc.stdout
