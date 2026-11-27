"""Tests of P02.12 (modules/P02_python_git/katas/ci.yml): a GitHub Actions workflow to fix.

The file is read with PyYAML, the same YAML rules as GitHub (YAML 1.1 for these points).
"""

import pytest

yaml = pytest.importorskip("yaml", reason="PyYAML nécessaire (uv pip install -r requirements.txt)")


def load(kata_file):
    text = kata_file("ci.yml").read_text(encoding="utf-8")
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        pytest.fail(
            f"attendu un fichier YAML valide, obtenu une erreur de lecture : {exc}", pytrace=False
        )
    if not isinstance(data, dict) or "jobs" not in data:
        pytest.fail(f"attendu un workflow avec une clé jobs, obtenu {data!r}", pytrace=False)
    return data


def the_job(data):
    jobs = data["jobs"]
    if len(jobs) != 1:
        pytest.fail(f"attendu un seul job, obtenu {list(jobs)}", pytrace=False)
    return next(iter(jobs.values()))


def run_commands(job):
    return [step["run"].strip() for step in job.get("steps", []) if "run" in step]


def test_triggers_push_main_and_pull_request(kata_file):
    data = load(kata_file)
    # YAML 1.1 reads the key `on` as the boolean True: PyYAML too (GitHub handles it).
    triggers = data.get("on", data.get(True))
    if isinstance(triggers, str):
        triggers = {triggers: None}
    elif isinstance(triggers, list):
        triggers = dict.fromkeys(triggers)
    push = (triggers or {}).get("push") or {}
    obtained = sorted(triggers or {})
    if "pull_request" not in (triggers or {}) or push.get("branches") != ["main"]:
        pytest.fail(
            f"déclencheurs : attendu ceux du contrat, obtenu {obtained} (push : {push!r})",
            pytrace=False,
        )


def test_matrix_python_versions(kata_file):
    job = the_job(load(kata_file))
    versions = job.get("strategy", {}).get("matrix", {}).get("python-version")
    if not isinstance(versions, list) or not all(isinstance(v, str) for v in versions):
        pytest.fail(
            "matrice python-version : attendu une liste de versions écrites comme des chaînes, "
            f"obtenu {versions!r}",
            pytrace=False,
        )
    if sorted(versions) != ["3.13", "3.14"]:
        pytest.fail(
            f"matrice python-version : attendu les deux versions du contrat, obtenu {versions!r}",
            pytrace=False,
        )


def test_steps_install_locked_dependencies_first(kata_file):
    job = the_job(load(kata_file))
    steps = job.get("steps", [])
    uses = [s.get("uses", "") for s in steps]
    commands = run_commands(job)
    obtained = [s.get("uses") or s.get("run") for s in steps]
    if not (
        len(uses) >= 2
        and uses[0].startswith("actions/checkout@")
        and uses[1].startswith("astral-sh/setup-uv@")
        and commands[:1] == ["uv sync --locked"]
    ):
        pytest.fail(
            "étapes : attendu les étapes 1 à 3 du contrat, dans l'ordre, avant toute autre "
            f"commande, obtenu {obtained}",
            pytrace=False,
        )
    setup = steps[1].get("with", {})
    if setup.get("python-version") != "${{ matrix.python-version }}":
        pytest.fail(
            "setup-uv : attendu la version de Python de la matrice (étape 2 du contrat), "
            f"obtenu {setup!r}",
            pytrace=False,
        )


def test_quality_checks_in_order(kata_file):
    commands = run_commands(the_job(load(kata_file)))
    expected = ["uv run ruff check .", "uv run ruff format --check .", "uv run pytest"]
    checks = [c for c in commands if c != "uv sync --locked"]
    if checks != expected:
        pytest.fail(
            f"vérifications : attendu les étapes 4 à 6 du contrat, dans l'ordre, obtenu {checks}",
            pytrace=False,
        )
