"""Tests of P03.8 (modules/P03_docker/katas/.dockerignore): what goes to the build context.

A fake ML project is created in a temporary folder. The first test applies the rules of
Docker (ported from moby/patternmatcher) in Python; the second asks BuildKit itself which
files it receives (Docker needed)."""

import os
import re
import shutil

import pytest

KATA = ".dockerignore"

KEEP = [
    "src/trivision/__init__.py",
    "src/trivision/model.py",
    "src/trivision/data/__init__.py",  # code (a package named data), not a dataset
    "tests/test_model.py",
    "pyproject.toml",
    "uv.lock",
    "README.md",
    "Dockerfile",
    ".env.example",
]
EXCLUDE = [
    ".git/HEAD",
    ".git/objects/ab/cdef0123",
    ".venv/bin/python",
    ".venv/lib/python3.13/site-packages/numpy/__init__.py",
    "__pycache__/conftest.cpython-313.pyc",
    "src/trivision/__pycache__/model.cpython-313.pyc",
    "tests/__pycache__/test_model.cpython-313-pytest-8.4.2.pyc",
    "src/trivision/legacy.pyc",
    ".pytest_cache/v/cache/lastfailed",
    "notebooks/.ipynb_checkpoints/explore-checkpoint.ipynb",
    ".env",
    "data/raw/images.zip",
    "data/processed/train.parquet",
    "models/classifier.onnx",
    "src/trivision/weights/best.pt",
    "model.safetensors",
]


def make_project(root):
    for rel in KEEP + EXCLUDE:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(f"{rel}\n", encoding="utf-8")


# --- The rules of Docker, ported from github.com/moby/patternmatcher -------------------


def read_patterns(text):
    """(regex, exclusion) for each line, as BuildKit reads a .dockerignore."""
    patterns = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        exclusion = line.startswith("!")
        if exclusion:
            line = line[1:].strip()
        line = os.path.normpath(line).replace(os.sep, "/")
        if len(line) > 1 and line.startswith("/"):
            line = line[1:]
        patterns.append((to_regex(line), exclusion))
    return patterns


def to_regex(pattern):
    out, i = "^", 0
    while i < len(pattern):
        ch = pattern[i]
        if ch == "*":
            if pattern[i + 1 : i + 2] == "*":
                i += 1
                if pattern[i + 1 : i + 2] == "/":
                    i += 1
                out += ".*" if i + 1 >= len(pattern) else "(.*/)?"
            else:
                out += "[^/]*"
        elif ch == "?":
            out += "[^/]"
        elif ch in "[]":
            out += ch
        elif ch == "\\" and i + 1 < len(pattern):
            i += 1
            out += re.escape(pattern[i])
        else:
            out += re.escape(ch)
        i += 1
    return re.compile(out + "$")


def is_excluded(path, patterns):
    """MatchesOrParentMatches: the file, or one of its parent folders, matches."""
    parts = path.split("/")
    parents = ["/".join(parts[: i + 1]) for i in range(len(parts) - 1)]
    matched = False
    for regex, exclusion in patterns:
        if exclusion != matched:
            continue
        hit = bool(regex.match(path)) or any(regex.match(p) for p in parents)
        if hit:
            matched = not exclusion
    return matched


def wrong_files(sent):
    """Files sent but expected excluded, and files expected kept but not sent."""
    leaked = sorted(f for f in EXCLUDE if f in sent)
    lost = sorted(f for f in KEEP if f not in sent)
    return leaked, lost


def report(leaked, lost):
    parts = []
    if leaked:
        parts.append(f"envoyés à tort : {leaked}")
    if lost:
        parts.append(f"exclus à tort : {lost}")
    return " ; ".join(parts)


def test_build_context_follows_the_contract(kata_file):
    patterns = read_patterns(kata_file(KATA).read_text(encoding="utf-8"))
    sent = {f for f in KEEP + EXCLUDE if not is_excluded(f, patterns)}
    leaked, lost = wrong_files(sent)
    if leaked or lost:
        pytest.fail(
            f"contexte de build : attendu exactement les fichiers du contrat, obtenu "
            f"{report(leaked, lost)}",
            pytrace=False,
        )


@pytest.mark.docker
def test_buildkit_receives_the_expected_files(kata_file, tmp_path, helpers):
    """BuildKit is the oracle: export the received context to a folder (no image, no network)."""
    project = tmp_path / "project"
    make_project(project)
    shutil.copy(kata_file(KATA), project / ".dockerignore")
    recipe = tmp_path / "Dockerfile.list"
    recipe.write_text("FROM scratch\nCOPY . /\n", encoding="utf-8")
    out = tmp_path / "out"
    proc = helpers.docker(
        "build",
        "-q",
        "-f",
        str(recipe),
        "--output",
        f"type=local,dest={out}",
        str(project),
        timeout=120,
    )
    if proc.returncode != 0:
        pytest.fail(
            f"build de contrôle : attendu un succès, obtenu {helpers.build_error(proc.stderr)}",
            pytrace=False,
        )
    sent = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    leaked, lost = wrong_files(sent)
    if leaked or lost:
        pytest.fail(
            f"contexte reçu par BuildKit : attendu exactement les fichiers du contrat, obtenu "
            f"{report(leaked, lost)}",
            pytrace=False,
        )
