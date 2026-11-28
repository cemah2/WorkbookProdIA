"""Tests of P03.10 (modules/P03_docker/katas/cache.Dockerfile): a Dockerfile that rebuilds
everything at each change. The last test builds it twice and reads the log (Docker needed)."""

import json
import re
import uuid

import pytest

KATA = "cache.Dockerfile"


def sync_index(instructions):
    return next(
        (i for i, (kw, args) in enumerate(instructions) if kw == "RUN" and "uv sync" in args), None
    )


def test_code_copied_after_the_dependencies(kata_file, dockerfile):
    ins = dockerfile(kata_file(KATA))
    sync = sync_index(ins)
    if sync is None:
        pytest.fail("installation : attendu RUN uv sync, obtenu aucune", pytrace=False)
    before = [args for kw, args in ins[:sync] if kw in ("COPY", "ADD") and "--from" not in args]
    sources = [s for args in before for s in args.split()[:-1] if not s.startswith("--")]
    extra = [s for s in sources if s not in ("pyproject.toml", "uv.lock")]
    if extra:
        pytest.fail(
            "avant uv sync : attendu la copie des seuls fichiers qui décrivent les dépendances, "
            f"obtenu COPY {' '.join(extra)}",
            pytrace=False,
        )


def test_version_does_not_touch_the_dependencies(kata_file, dockerfile):
    ins = dockerfile(kata_file(KATA))
    sync = sync_index(ins)
    if sync is None:
        pytest.fail("installation : attendu RUN uv sync, obtenu aucune", pytrace=False)
    early = [f"{kw} {args}" for kw, args in ins[:sync] if "VERSION" in args]
    if early:
        pytest.fail(
            f"VERSION avant uv sync : attendu aucune mention, obtenu {early}", pytrace=False
        )
    envs = [args for kw, args in ins[sync:] if kw == "ENV"]
    if not any(re.search(r"APP_VERSION\s*=?\s*\$\{?VERSION\}?", e) for e in envs):
        pytest.fail(
            f"APP_VERSION : attendu une variable remplie avec VERSION, obtenu ENV {envs}",
            pytrace=False,
        )


def step_status(log, needle):
    """'CACHED', 'DONE' or None for the build step whose title contains `needle`."""
    match = re.search(r"^#(\d+) \[[^\]]*\] [^\n]*" + re.escape(needle), log, re.M)
    if not match:
        return None
    step = match.group(1)
    if re.search(rf"^#{step} CACHED", log, re.M):
        return "CACHED"
    return "DONE" if re.search(rf"^#{step} DONE", log, re.M) else "?"


@pytest.mark.docker
@pytest.mark.network
def test_second_build_reuses_the_dependencies(kata_file, wordstore_copy, helpers):
    path = kata_file(KATA)
    run = uuid.uuid4().hex[:10]
    tag = f"wpia-p03-cache-{run}"
    # Values unique to this run: the second build can never be found whole in the cache
    # of an earlier run, so only a well-ordered Dockerfile keeps `uv sync` CACHED.
    version = f"0.2.0+{run}"
    try:
        first = helpers.docker(
            "build",
            "--progress=plain",
            "-f",
            str(path),
            "--build-arg",
            "VERSION=0.1.0",
            "-t",
            tag,
            str(wordstore_copy),
            timeout=600,
        )
        if first.returncode != 0:
            pytest.fail(
                f"premier build : attendu un succès, obtenu {helpers.build_error(first.stderr)}",
                pytrace=False,
            )
        app = wordstore_copy / "app.py"
        app.write_text(
            app.read_text(encoding="utf-8") + f"\n# a change in the code ({run})\n",
            encoding="utf-8",
        )
        second = helpers.docker(
            "build",
            "--progress=plain",
            "-f",
            str(path),
            "--build-arg",
            f"VERSION={version}",
            "-t",
            tag,
            str(wordstore_copy),
            timeout=600,
        )
        if second.returncode != 0:
            pytest.fail(
                f"second build : attendu un succès, obtenu {helpers.build_error(second.stderr)}",
                pytrace=False,
            )
        status = step_status(second.stderr, "uv sync")
        if status != "CACHED":
            pytest.fail(
                "second build (app.py modifié, nouvelle VERSION) : attendu l'étape uv sync CACHED, "
                f"obtenu {status or 'aucune étape uv sync'}",
                pytrace=False,
            )
        env = helpers.docker("image", "inspect", tag, "--format", "{{json .Config.Env}}").stdout
        app_version = [e for e in json.loads(env or "[]") if e.startswith("APP_VERSION=")]
        if f"APP_VERSION={version}" not in app_version:
            pytest.fail(
                f"APP_VERSION dans l'image : attendu {version}, obtenu {app_version or 'aucune'}",
                pytrace=False,
            )
    finally:
        helpers.docker("rmi", "-f", tag, timeout=120)
