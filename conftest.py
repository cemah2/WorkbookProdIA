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

Other fixtures: ``kata_file("backup.sh")`` (path of a non-Python kata), ``expect_error``
(an expected exception, with a message for a novice) and ``cpp_kata("ops.cpp", "P14.5")``
(a C++ kata compiled into a Python module with pybind11).
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import sysconfig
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


def no_nvidia_gpu() -> bool:
    """True when no NVIDIA GPU is visible (checked without importing torch)."""
    return shutil.which("nvidia-smi") is None and not Path("/dev/nvidiactl").exists()


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "docker: needs a working Docker engine")
    config.addinivalue_line("markers", "gpu: needs a CUDA GPU (run it on Kaggle, BIBLE §4.2)")
    config.addinivalue_line("markers", "network: needs internet access")
    config.addinivalue_line("markers", "slow: long test (skip with -m 'not slow')")
    # P19: without a GPU, Triton kernels run in Triton's interpreter. The variable must be set
    # before anything imports triton.language (torch.utils.flop_counter does, in P09's tests):
    # Triton reads it when it defines its own @triton.jit functions (tl.sigmoid, tl.max...).
    if no_nvidia_gpu():
        os.environ.setdefault("TRITON_INTERPRET", "1")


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
# C++ katas: compiled into a Python module with pybind11 (P14)
# ---------------------------------------------------------------------------

NOT_IMPLEMENTED_CPP = re.compile(r"not implemented: (P\d{2}\.\d+)")
_cpp_builds: dict[tuple[str, str], object] = {}


class CppKataError(Exception):
    """The C++ kata does not compile: the message carries the compiler's first errors."""


class _CppModule:
    """A compiled C++ kata, seen as a Python module.

    A C++ stub throws ``std::logic_error("not implemented: P14.5")``, which pybind11 turns into
    a ``RuntimeError``: it becomes a ``NotImplementedError`` again (⏳ for the learner). A
    function that the module does not define yet is shown the same way.
    """

    def __init__(self, module, exercise: str) -> None:
        self._module = module
        self._exercise = exercise

    def __getattr__(self, name: str):
        try:
            value = getattr(self._module, name)
        except AttributeError:
            raise NotImplementedError(
                f"{self._exercise} : la fonction {name} n'est pas dans le module "
                f"{self._module.__name__} (as-tu écrit sa ligne m.def ?)"
            ) from None
        if not callable(value):
            return value

        def call(*args, **kwargs):
            try:
                return value(*args, **kwargs)
            except RuntimeError as error:
                match = NOT_IMPLEMENTED_CPP.search(str(error))
                if match:
                    raise NotImplementedError(match.group(1)) from None
                raise

        call.__name__ = name
        call.__doc__ = getattr(value, "__doc__", None)
        return call


def cpp_compiler() -> str | None:
    """The C++ compiler to use: $CXX, else c++, else g++ (None if there is none)."""
    return os.environ.get("CXX") or shutil.which("c++") or shutil.which("g++")


def compile_cpp_module(source: Path, include_dir: Path, build_dir: Path) -> Path:
    """Compile ``source`` (it holds a PYBIND11_MODULE named like the file) into an extension.

    ``include_dir`` is searched by ``#include "..."``. Raise CppKataError on a compiler error.
    """
    import pybind11  # noqa: PLC0415 (only the C++ katas need it)

    compiler = cpp_compiler()
    if compiler is None:
        raise FileNotFoundError("no C++ compiler")
    build_dir.mkdir(parents=True, exist_ok=True)
    target = build_dir / f"{source.stem}{sysconfig.get_config_var('EXT_SUFFIX')}"
    cmd = [
        compiler,
        "-O2",
        "-std=c++20",
        "-shared",
        "-fPIC",
        "-fvisibility=hidden",
        "-Wall",
        "-Wextra",
        f"-I{sysconfig.get_paths()['include']}",
        f"-I{pybind11.get_include()}",
        f"-I{include_dir}",
        str(source),
        "-o",
        str(target),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300, check=False)
    if proc.returncode != 0:
        lines = proc.stderr.strip().splitlines()
        errors = [i for i, line in enumerate(lines) if "error" in line]
        start = max(errors[0] - 2, 0) if errors else 0
        raise CppKataError("\n".join(lines[start : start + 25]))
    return target


def load_extension(path: Path, module_name: str):
    """Import a compiled extension module from its file."""
    loader = importlib.machinery.ExtensionFileLoader(module_name, str(path))
    spec = importlib.util.spec_from_file_location(module_name, path, loader=loader)
    if spec is None:
        raise ImportError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


@pytest.fixture
def cpp_kata(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory):
    """Return a builder for C++ katas, compiled with pybind11 (P14).

    ``cpp_kata("postprocess.cpp", "P14.5")`` compiles the kata itself (it holds its
    ``PYBIND11_MODULE``); ``cpp_kata("preprocess.hpp", "P14.6", bindings="x_bindings.cpp")``
    compiles ``tests/x_bindings.cpp`` of the module, which includes the kata header.
    """

    def build(name: str, exercise: str, bindings: str | None = None) -> _CppModule:
        module_dir, path, impl = _existing_kata(request, name)
        if cpp_compiler() is None:
            pytest.skip("compilateur C++ absent : `sudo apt install g++` (P14, lab étape A)")
        if importlib.util.find_spec("pybind11") is None:
            pytest.skip("pybind11 absent : `uv pip install -r requirements.txt` (P14)")
        source = module_dir / "tests" / bindings if bindings else path
        digest = hashlib.sha256(path.read_bytes() + source.read_bytes()).hexdigest()[:16]
        key = (str(source), digest)
        if key not in _cpp_builds:
            build_dir = tmp_path_factory.getbasetemp() / "cpp" / f"{impl}_{source.stem}_{digest}"
            try:
                target = compile_cpp_module(source, path.parent, build_dir)
                _cpp_builds[key] = load_extension(target, source.stem)
            except CppKataError as error:
                _cpp_builds[key] = error
        built = _cpp_builds[key]
        if isinstance(built, CppKataError):
            rel = path.relative_to(ROOT) if path.is_relative_to(ROOT) else path
            pytest.fail(
                f"compilation de {rel} : attendu un module compilé, obtenu des erreurs du "
                f"compilateur :\n{built}",
                pytrace=False,
            )
        return _CppModule(built, exercise)

    return build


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
