"""Tests of P03.7 (modules/P03_docker/katas/wordstore.Dockerfile): a Dockerfile to write.

The first tests read the file; the last ones build the image and run it (Docker needed).
"""

import re

import pytest

KATA = "wordstore.Dockerfile"


def stages(instructions):
    """The FROM image of each stage, in order."""
    return [args.split()[0] for kw, args in instructions if kw == "FROM"]


def index_of(instructions, predicate):
    return next((i for i, item in enumerate(instructions) if predicate(*item)), None)


def copies_code(kw, args):
    """A COPY (without --from) that copies app.py, directly or with the whole context."""
    if kw not in ("COPY", "ADD") or "--from" in args:
        return False
    sources = [a for a in args.split() if not a.startswith("--")][:-1]
    return any(s in ("app.py", ".", "./", "*") for s in sources)


def test_base_image(kata_file, dockerfile):
    images = stages(dockerfile(kata_file(KATA)))
    final = images[-1] if images else None
    if final != "python:3.13-slim":
        pytest.fail(f"image de base : attendu python:3.13-slim, obtenu {final}", pytrace=False)


def test_uv_pinned(kata_file, dockerfile):
    text = "\n".join(args for _, args in dockerfile(kata_file(KATA)))
    refs = re.findall(r"ghcr\.io/astral-sh/uv(?::([\w.-]+))?", text)
    if not refs or not all(re.fullmatch(r"\d+\.\d+\.\d+", tag or "") for tag in refs):
        found = [f"uv:{tag}" if tag else "uv (sans version)" for tag in refs] or "aucune"
        pytest.fail(
            f"image de uv : attendu ghcr.io/astral-sh/uv à une version fixe x.y.z, obtenu {found}",
            pytrace=False,
        )


def test_workdir(kata_file, dockerfile):
    workdirs = [args for kw, args in dockerfile(kata_file(KATA)) if kw == "WORKDIR"]
    if "/app" not in workdirs:
        pytest.fail(f"dossier de travail : attendu /app, obtenu {workdirs}", pytrace=False)


def test_dependencies_before_code(kata_file, dockerfile):
    ins = dockerfile(kata_file(KATA))
    sync = index_of(ins, lambda kw, args: kw == "RUN" and "uv sync" in args)
    code = index_of(ins, copies_code)
    if sync is None:
        pytest.fail(
            "installation : attendu une instruction RUN uv sync, obtenu aucune", pytrace=False
        )
    flags = ins[sync][1]
    if "--locked" not in flags or "--no-dev" not in flags:
        pytest.fail(
            f"installation : attendu les dépendances verrouillées, sans le groupe de "
            f"développement, obtenu RUN {flags}",
            pytrace=False,
        )
    if code is None or code < sync:
        where = "aucune copie de app.py" if code is None else f"COPY {ins[code][1]} avant uv sync"
        pytest.fail(
            f"ordre des couches : attendu uv sync avant la copie du code, obtenu {where}",
            pytrace=False,
        )


def test_runs_as_non_root_user(kata_file, dockerfile):
    users = [args for kw, args in dockerfile(kata_file(KATA)) if kw == "USER"]
    last = users[-1].split(":")[0] if users else "root (aucune instruction USER)"
    if last in ("root", "0") or not users:
        pytest.fail(f"utilisateur : attendu un utilisateur non root, obtenu {last}", pytrace=False)


def test_expose_8000(kata_file, dockerfile):
    ports = " ".join(args for kw, args in dockerfile(kata_file(KATA)) if kw == "EXPOSE").split()
    if not any(p.split("/")[0] == "8000" for p in ports):
        pytest.fail(f"EXPOSE : attendu le port 8000, obtenu {ports or 'aucun'}", pytrace=False)


def test_default_command_exec_form(kata_file, dockerfile, helpers):
    ins = dockerfile(kata_file(KATA))
    if any(kw == "ENTRYPOINT" for kw, _ in ins):
        pytest.fail(
            "commande par défaut : attendu un CMD, obtenu un ENTRYPOINT (les mots passés après "
            "le nom de l'image deviendraient des arguments de app.py)",
            pytrace=False,
        )
    commands = [args for kw, args in ins if kw == "CMD"]
    if not commands:
        pytest.fail("commande par défaut : attendu un CMD, obtenu aucun", pytrace=False)
    form = helpers.exec_form(commands[-1])
    if form is None or "app.py" not in " ".join(form):
        pytest.fail(
            "commande par défaut : attendu la forme exec (tableau JSON) qui lance app.py, "
            f"obtenu CMD {commands[-1]}",
            pytrace=False,
        )


@pytest.mark.docker
@pytest.mark.network
def test_image_runs_as_non_root(kata_file, image_of, helpers):
    tag = image_of(kata_file(KATA))
    proc = helpers.docker("run", "--rm", "--entrypoint", "id", tag, "-u")
    uid = proc.stdout.strip() or helpers.last_lines(proc.stderr)
    if proc.returncode != 0 or uid == "0":
        pytest.fail(
            f"UID dans le conteneur : attendu autre chose que 0, obtenu {uid}", pytrace=False
        )


@pytest.mark.docker
@pytest.mark.network
def test_image_python_is_the_venv(kata_file, image_of, helpers):
    tag = image_of(kata_file(KATA))
    proc = helpers.docker("run", "--rm", tag, "python", "-c", "import psycopg; print('ok')")
    if proc.stdout.strip() != "ok":
        pytest.fail(
            f'`python -c "import psycopg"` dans le conteneur : attendu ok, obtenu '
            f"{helpers.last_lines(proc.stderr, 1)}",
            pytrace=False,
        )
    proc = helpers.docker("run", "--rm", tag, "python", "-c", "import pytest")
    if proc.returncode == 0:
        pytest.fail(
            "groupe de développement : attendu pytest absent de l'image, obtenu pytest installé",
            pytrace=False,
        )


@pytest.mark.docker
@pytest.mark.network
def test_default_command_starts_the_service(kata_file, image_of, helpers):
    tag = image_of(kata_file(KATA))
    # No database: the service must start, fail to reach it, and say so (exit code 1).
    proc = helpers.docker("run", "--rm", "-e", "DB_HOST=127.0.0.1", tag, timeout=60)
    if proc.returncode != 1 or "cannot reach the database" not in proc.stderr:
        pytest.fail(
            "commande par défaut : attendu le démarrage de app.py (message `cannot reach the "
            f"database`, code 1, faute de base), obtenu le code {proc.returncode} : "
            f"{helpers.last_lines(proc.stderr + proc.stdout, 2)}",
            pytrace=False,
        )
