"""Helpers shared by the P03 tests: read a Dockerfile, run Docker, build an image once."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import uuid
from pathlib import Path

import pytest

MODULE = Path(__file__).resolve().parent.parent
WORDSTORE = MODULE / "lab" / "depart" / "wordstore"  # the build context of the katas


def parse_dockerfile(text: str) -> list[tuple[str, str]]:
    """Instructions of a Dockerfile as (KEYWORD, arguments), continuation lines joined."""
    instructions: list[tuple[str, str]] = []
    current = ""
    for raw in text.splitlines():
        line = raw.strip()
        if not current and (not line or line.startswith("#")):
            continue
        if current and line.startswith("#"):
            continue  # a comment inside a continued instruction
        if line.endswith("\\"):
            current += line[:-1].strip() + " "
            continue
        current += line
        keyword, _, args = current.strip().partition(" ")
        instructions.append((keyword.upper(), args.strip()))
        current = ""
    if current.strip():
        keyword, _, args = current.strip().partition(" ")
        instructions.append((keyword.upper(), args.strip()))
    return instructions


def exec_form(args: str) -> list[str] | None:
    """The JSON array of an exec-form CMD or ENTRYPOINT, or None for the shell form."""
    try:
        value = json.loads(args)
    except json.JSONDecodeError:
        return None
    return value if isinstance(value, list) and all(isinstance(x, str) for x in value) else None


def docker(*args: str, timeout: int = 300, cwd: Path | None = None) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["docker", *args], capture_output=True, text=True, timeout=timeout, cwd=cwd, check=False
    )


def last_lines(text: str, n: int = 6) -> str:
    lines = [line for line in text.strip().splitlines() if line.strip()]
    return " | ".join(lines[-n:])


def build_error(log: str) -> str:
    """The useful part of a failed build log: the error lines, not the source excerpt."""
    lines = [line.strip() for line in log.splitlines() if line.strip()]
    errors = [line for line in lines if "error" in line.lower() and not line.startswith(">>>")]
    return " | ".join(errors[-3:]) if errors else last_lines(log)


@pytest.fixture
def dockerfile():
    """Return a reader: ``dockerfile(path)`` gives the list of (KEYWORD, arguments)."""

    def read(path: Path) -> list[tuple[str, str]]:
        return parse_dockerfile(Path(path).read_text(encoding="utf-8"))

    return read


@pytest.fixture(scope="session")
def built_images():
    """Images built during the session, removed at the end."""
    images: dict[Path, tuple[str | None, str]] = {}
    yield images
    tags = [tag for tag, _ in images.values() if tag]
    if tags and shutil.which("docker"):
        docker("rmi", "-f", *tags, timeout=120)


@pytest.fixture
def image_of(built_images):
    """Return a builder: ``image_of(dockerfile_path)`` builds it once (context: wordstore).

    It returns the tag of the image, or fails the test with the end of the build log.
    """

    def build(path: Path) -> str:
        path = Path(path).resolve()
        if path not in built_images:
            tag = f"wpia-p03-test-{uuid.uuid4().hex[:10]}"
            proc = docker("build", "-q", "-f", str(path), "-t", tag, str(WORDSTORE), timeout=600)
            built_images[path] = (tag if proc.returncode == 0 else None, proc.stderr)
        tag, log = built_images[path]
        if tag is None:
            pytest.fail(
                "construction de l'image : attendu un build réussi, obtenu une erreur : "
                f"{build_error(log)}",
                pytrace=False,
            )
        return tag

    return build


@pytest.fixture
def wordstore_copy(tmp_path):
    """A fresh copy of the wordstore build context, that a test may modify."""
    target = tmp_path / "wordstore"
    shutil.copytree(WORDSTORE, target, ignore=shutil.ignore_patterns(".venv", "__pycache__"))
    return target


def size_in_bytes(text: str) -> float:
    """'256M' -> 268435456 (the units of Compose: b, k, m, g, with optional B)."""
    match = re.fullmatch(r"\s*([\d.]+)\s*([bkmg]?)b?\s*", str(text).lower())
    if not match:
        raise ValueError(f"not a size: {text!r}")
    number, unit = match.groups()
    return float(number) * {"": 1, "b": 1, "k": 2**10, "m": 2**20, "g": 2**30}[unit]


@pytest.fixture
def helpers():
    """Small functions for the tests (fixtures are the way to share them across files)."""

    class Helpers:
        docker = staticmethod(docker)
        exec_form = staticmethod(exec_form)
        last_lines = staticmethod(last_lines)
        build_error = staticmethod(build_error)
        size_in_bytes = staticmethod(size_in_bytes)
        wordstore = WORDSTORE

    return Helpers
