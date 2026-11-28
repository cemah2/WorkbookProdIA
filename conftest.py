"""Pytest configuration shared by every module of WorkbookProdIA.

Which code do the tests check? The ``--impl`` option decides:

* ``--impl=learner`` (default): YOUR code, in ``mon_travail/<module>/katas/``.
  A missing file is skipped (run ``python tools/start_module.py <module>``);
  a function that still raises ``NotImplementedError`` is shown as ⏳ (to do).
* ``--impl=ref``: the reference implementation, ``modules/<module>/solutions/katas/``.
  It must pass every test.
* ``--impl=stubs``: the stubs, ``modules/<module>/katas/``. Every test must FAIL
  on them (a test that passes on a stub checks nothing); see tools/check_repo.py.

Usage inside a test file (``modules/<module>/tests/test_<theme>.py``)::

    def test_something(kata):
        m = kata("premiers_pas")          # loads katas/premiers_pas.py
        assert m.min_max_scale([1.0, 3.0]) == [0.0, 1.0]
"""

from __future__ import annotations

import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent
IMPLS = ("learner", "ref", "stubs")
TODO_MARK = "⏳"
MISSING_MARK = "📂"

_loaded: dict[Path, object] = {}


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--impl",
        choices=IMPLS,
        default="learner",
        help="code under test: learner (mon_travail/, default), ref (solutions/) or stubs (katas/)",
    )


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "docker: needs a working Docker engine")
    config.addinivalue_line("markers", "gpu: needs a CUDA GPU (run it on Kaggle, BIBLE §4.2)")
    config.addinivalue_line("markers", "network: needs internet access")
    config.addinivalue_line("markers", "slow: long test (skip with -m 'not slow')")


# ---------------------------------------------------------------------------
# Locating and loading a kata
# ---------------------------------------------------------------------------


def module_dir_of(test_path: Path) -> Path:
    """Return ``modules/<module>`` for a test file ``modules/<module>/tests/test_x.py``."""
    test_path = Path(test_path).resolve()
    if test_path.parent.name != "tests":
        raise RuntimeError(f"a kata test must live in <module>/tests/, not in {test_path.parent}")
    return test_path.parent.parent


def module_code(module_dir: Path) -> str:
    """``P07_pytorch_capot`` -> ``P07``."""
    return module_dir.name.split("_", 1)[0]


def kata_path(module_dir: Path, name: str, impl: str, root: Path = ROOT) -> Path:
    """Where the kata file lives for a given implementation.

    ``name`` without extension means a Python kata (``<name>.py``); a name with an
    extension (``backup.sh``, ``Dockerfile.api``) is used as is.
    """
    filename = name if "." in name else f"{name}.py"
    if impl == "learner":
        return root / "mon_travail" / module_dir.name / "katas" / filename
    if impl == "ref":
        return module_dir / "solutions" / "katas" / filename
    if impl == "stubs":
        return module_dir / "katas" / filename
    raise ValueError(f"unknown impl {impl!r}; expected one of {IMPLS}")


def load_file(path: Path, unique_name: str):
    """Import a Python file under a unique module name (its folder is importable while loading)."""
    path = path.resolve()
    if path in _loaded:
        return _loaded[path]
    spec = importlib.util.spec_from_file_location(unique_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[unique_name] = module
    sys.path.insert(0, str(path.parent))
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(unique_name, None)
        raise
    finally:
        sys.path.remove(str(path.parent))
    _loaded[path] = module
    return module


def _existing_kata(request: pytest.FixtureRequest, name: str) -> tuple[Path, Path, str]:
    """(module_dir, path, impl) of a kata file; skip (learner) or fail if it is missing."""
    impl = request.config.getoption("--impl")
    module_dir = module_dir_of(Path(request.node.path))
    path = kata_path(module_dir, name, impl)
    if not path.exists():
        if impl == "learner":
            rel = path.relative_to(ROOT)
            pytest.skip(
                f"{MISSING_MARK} {rel} absent : lance `python tools/start_module.py "
                f"{module_code(module_dir)}`"
            )
        raise FileNotFoundError(f"kata file not found: {path}")
    return module_dir, path, impl


@pytest.fixture
def kata(request: pytest.FixtureRequest):
    """Return a loader: ``kata("theme")`` imports the Python kata file of the current module."""

    def load(name: str):
        module_dir, path, impl = _existing_kata(request, name)
        unique = f"wpia_{module_dir.name}_{name}_{impl}"
        return load_file(path, unique)

    return load


@pytest.fixture
def expect_error():
    """Return a checker: ``expect_error(ValueError, lambda: f(x), "f with x")``.

    Unlike ``pytest.raises``, its failure message follows the workbook rule
    (first line: what was expected, what was obtained), in French.
    """

    def check(exc_type: type[BaseException], call, description: str) -> None:
        try:
            result = call()
        except exc_type:
            return
        except NotImplementedError:
            raise  # a kata not written yet: shown as ⏳, not as a wrong exception
        except Exception as other:  # any other exception is a bug of the code under test
            pytest.fail(
                f"{description} : attendu une exception {exc_type.__name__}, obtenu "
                f"{type(other).__name__} : {other}",
                pytrace=False,
            )
        pytest.fail(
            f"{description} : attendu une exception {exc_type.__name__}, obtenu le résultat "
            f"{result!r}",
            pytrace=False,
        )

    return check


@pytest.fixture
def kata_file(request: pytest.FixtureRequest):
    """Return a locator: ``kata_file("backup.sh")`` gives the path of a non-Python kata file."""

    def locate(name: str) -> Path:
        _, path, _ = _existing_kata(request, name)
        return path

    return locate


# ---------------------------------------------------------------------------
# Optional tools: skip tests that need what this machine does not have
# ---------------------------------------------------------------------------


def _docker_available() -> bool:
    if shutil.which("docker") is None:
        return False
    try:
        return (
            subprocess.run(
                ["docker", "info"], capture_output=True, timeout=20, check=False
            ).returncode
            == 0
        )
    except (OSError, subprocess.SubprocessError):
        return False


def _gpu_available() -> bool:
    try:
        import torch  # noqa: PLC0415 (imported only when a test needs it)
    except ImportError:
        return False
    return bool(torch.cuda.is_available())


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    checks = {
        "docker": (_docker_available, "Docker absent ou arrêté (voir le module P03)"),
        "gpu": (_gpu_available, "pas de GPU CUDA : à lancer sur Kaggle (🚀, BIBLE §4.2)"),
    }
    cache: dict[str, bool] = {}
    for item in items:
        for marker, (check, reason) in checks.items():
            if item.get_closest_marker(marker) is None:
                continue
            if marker not in cache:
                cache[marker] = check()
            if not cache[marker]:
                item.add_marker(pytest.mark.skip(reason=reason))


# ---------------------------------------------------------------------------
# Reporting: ⏳ for unfinished katas, and a summary for the learner
# ---------------------------------------------------------------------------


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item: pytest.Item, call: pytest.CallInfo):
    outcome = yield
    report = outcome.get_result()
    if (
        report.when == "call"
        and call.excinfo is not None
        and call.excinfo.errisinstance(NotImplementedError)
        and item.config.getoption("--impl") == "learner"
    ):
        exercise = str(call.excinfo.value) or "?"
        report.outcome = "skipped"
        report.longrepr = (
            str(item.path),
            item.location[1] or 0,
            f"{TODO_MARK} pas encore fait : {exercise} ({item.name})",
        )


def pytest_terminal_summary(terminalreporter, exitstatus, config: pytest.Config) -> None:
    stats = terminalreporter.stats
    passed = len(stats.get("passed", []))
    failed = len(stats.get("failed", [])) + len(stats.get("error", []))
    skipped = stats.get("skipped", [])
    todo = sum(1 for rep in skipped if TODO_MARK in str(rep.longrepr))
    missing = sum(1 for rep in skipped if MISSING_MARK in str(rep.longrepr))
    other = len(skipped) - todo - missing
    if passed + failed + len(skipped) == 0:
        return
    impl = config.getoption("--impl")
    terminalreporter.write_sep("-", f"Bilan ({impl})")
    for rep in stats.get("failed", []) + stats.get("error", []):
        crash = getattr(getattr(rep, "longrepr", None), "reprcrash", None)
        message = (getattr(crash, "message", "") or str(rep.longrepr)).strip().splitlines()
        first = message[0] if message else "?"
        name = rep.nodeid.split("::", 1)[-1]
        terminalreporter.write_line(f"❌ {name} → {first[:400]}")
    exercises: dict[str, int] = {}
    for rep in skipped:
        text = str(rep.longrepr)
        if TODO_MARK in text:
            match = re.search(r"pas encore fait : (\S+)", text)
            key = match.group(1) if match else "?"
            exercises[key] = exercises.get(key, 0) + 1
    if exercises:
        listing = ", ".join(
            f"{k} ({n} test{'s' if n > 1 else ''})" for k, n in sorted(exercises.items())
        )
        terminalreporter.write_line(f"{TODO_MARK} à faire : {listing}")
    parts = [
        f"✅ {passed} réussi(s)",
        f"❌ {failed} à corriger",
        f"{TODO_MARK} {todo} pas encore fait(s)",
    ]
    if missing:
        parts.append(f"{MISSING_MARK} {missing} sans copie dans mon_travail/")
    if other:
        parts.append(f"⏭️ {other} sauté(s) (outil absent)")
    terminalreporter.write_line(" · ".join(parts))
    if impl == "learner" and failed:
        terminalreporter.write_line(
            "Lis la ligne → de chaque échec : pour une AssertionError, elle dit ce qui était "
            "attendu et ce que ton code a renvoyé ; sinon, c'est l'erreur levée par ton code."
        )
