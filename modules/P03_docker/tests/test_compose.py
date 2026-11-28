"""Tests of P03.9 (modules/P03_docker/katas/compose.yaml): a Compose file to write.

The first tests read the YAML; the last one asks Docker Compose for its own reading of the
file (`docker compose config`), with every short syntax expanded (Docker needed)."""

import json
import shutil

import pytest

yaml = pytest.importorskip("yaml", reason="PyYAML nécessaire (uv pip install -r requirements.txt)")

KATA = "compose.yaml"


def load(kata_file):
    try:
        data = yaml.safe_load(kata_file(KATA).read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        pytest.fail(f"attendu un fichier YAML valide, obtenu une erreur : {exc}", pytrace=False)
    services = (data or {}).get("services") or {}
    if not isinstance(services, dict) or set(services) != {"db", "app"}:
        found = sorted(services) if isinstance(services, dict) else services
        pytest.fail(f"services : attendu db et app, obtenu {found}", pytrace=False)
    return data


def env_of(service):
    """The environment of a service as a dict (Compose accepts a mapping or a list)."""
    env = service.get("environment") or {}
    if isinstance(env, list):
        return dict(item.split("=", 1) if "=" in item else (item, None) for item in env)
    return {k: (None if v is None else str(v)) for k, v in env.items()}


def names(entries):
    """Names in a list of secrets (short syntax 'name' or long syntax {source: name})."""
    return [e if isinstance(e, str) else e.get("source") for e in entries or []]


def test_db_image_and_credentials(kata_file):
    db = load(kata_file)["services"]["db"]
    image = str(db.get("image", ""))
    if not (image == "postgres:18" or image.startswith(("postgres:18.", "postgres:18-"))):
        pytest.fail(f"image de db : attendu postgres:18, obtenu {image or 'aucune'}", pytrace=False)
    env = env_of(db)
    if "POSTGRES_PASSWORD" in env:
        pytest.fail(
            "mot de passe : attendu aucun mot de passe écrit dans le fichier, obtenu "
            "POSTGRES_PASSWORD",
            pytrace=False,
        )
    expected = {
        "POSTGRES_USER": "wordstore",
        "POSTGRES_DB": "wordstore",
        "POSTGRES_PASSWORD_FILE": "/run/secrets/db_password",
    }
    wrong = {k: env.get(k) for k, v in expected.items() if env.get(k) != v}
    if wrong or "db_password" not in names(db.get("secrets")):
        pytest.fail(
            f"variables et secret de db : attendu le contrat, obtenu {wrong or 'pas de secret'}",
            pytrace=False,
        )


def test_db_volume_healthcheck_and_no_ports(kata_file):
    db = load(kata_file)["services"]["db"]
    mounts = []
    for v in db.get("volumes") or []:
        if isinstance(v, str):
            source, _, rest = v.partition(":")
            mounts.append((source, rest.split(":")[0].rstrip("/")))
        else:
            mounts.append((v.get("source"), str(v.get("target", "")).rstrip("/")))
    if ("db-data", "/var/lib/postgresql") not in mounts:
        pytest.fail(
            f"volume de db : attendu db-data monté sur /var/lib/postgresql, obtenu {mounts}",
            pytrace=False,
        )
    healthcheck = db.get("healthcheck") or {}
    if "pg_isready" not in json.dumps(healthcheck.get("test")):
        pytest.fail(
            f"healthcheck de db : attendu pg_isready, obtenu {healthcheck.get('test')}",
            pytrace=False,
        )
    if not healthcheck.get("interval"):
        pytest.fail(
            "healthcheck de db : attendu un intervalle (interval), obtenu aucun : Docker "
            "attendrait 30 s avant le premier contrôle",
            pytrace=False,
        )
    if db.get("ports"):
        pytest.fail(f"ports de db : attendu aucun, obtenu {db['ports']}", pytrace=False)


def test_app_build_env_and_dependency(kata_file):
    app = load(kata_file)["services"]["app"]
    build = app.get("build")
    context = build.get("context") if isinstance(build, dict) else build
    if str(context).rstrip("/") not in ("./wordstore", "wordstore"):
        pytest.fail(f"build de app : attendu ./wordstore, obtenu {context}", pytrace=False)
    env = env_of(app)
    expected = {"DB_HOST": "db", "DB_PASSWORD_FILE": "/run/secrets/db_password"}
    wrong = {k: env.get(k) for k, v in expected.items() if env.get(k) != v}
    missing = [k for k in ("DB_NAME", "DB_USER") if not env.get(k)]
    if wrong or missing or "db_password" not in names(app.get("secrets")):
        pytest.fail(
            f"variables et secret de app : attendu le contrat, obtenu {wrong} (manquantes : "
            f"{missing})",
            pytrace=False,
        )
    depends = app.get("depends_on") or {}
    condition = depends.get("db", {}).get("condition") if isinstance(depends, dict) else None
    if condition != "service_healthy":
        pytest.fail(
            f"démarrage de app : attendu après db en bonne santé, obtenu depends_on {depends}",
            pytrace=False,
        )


def test_app_port_and_memory(kata_file, helpers):
    app = load(kata_file)["services"]["app"]
    ports = app.get("ports") or []
    ok = any(
        p == "127.0.0.1:8000:8000"
        or (
            isinstance(p, dict)
            and p.get("host_ip") == "127.0.0.1"
            and str(p.get("published")) == "8000"
            and int(p.get("target", 0)) == 8000
        )
        for p in ports
    )
    if not ok:
        pytest.fail(
            f"port de app : attendu 8000 publié sur 127.0.0.1, obtenu {ports}", pytrace=False
        )
    limit = ((app.get("deploy") or {}).get("resources") or {}).get("limits", {}).get(
        "memory"
    ) or app.get("mem_limit")
    try:
        too_big = limit is None or helpers.size_in_bytes(limit) > helpers.size_in_bytes("256M")
    except ValueError:
        too_big = True
    if too_big:
        pytest.fail(
            f"mémoire de app : attendu au plus 256M (deploy.resources.limits.memory ou "
            f"mem_limit), obtenu {limit}",
            pytrace=False,
        )


def test_top_level_volume_and_secret(kata_file):
    data = load(kata_file)
    secret = (data.get("secrets") or {}).get("db_password") or {}
    if (
        "db-data" not in (data.get("volumes") or {})
        or str(secret.get("file", "")).lstrip("./") != "db_password.txt"
    ):
        pytest.fail(
            f"déclarations : attendu le volume db-data et le secret db_password "
            f"(./db_password.txt), obtenu volumes {list(data.get('volumes') or {})}, "
            f"secrets {data.get('secrets')}",
            pytrace=False,
        )


@pytest.mark.docker
def test_compose_reads_it_as_expected(kata_file, tmp_path, helpers):
    """`docker compose config` validates the file and expands it: the reference reading."""
    shutil.copy(kata_file(KATA), tmp_path / "compose.yaml")
    (tmp_path / "wordstore").mkdir()
    (tmp_path / "db_password.txt").write_text("test\n", encoding="utf-8")
    proc = helpers.docker("compose", "config", "--format", "json", cwd=tmp_path, timeout=60)
    if proc.returncode != 0:
        pytest.fail(
            f"docker compose config : attendu un fichier valide, obtenu "
            f"{helpers.last_lines(proc.stderr, 2)}",
            pytrace=False,
        )
    services = json.loads(proc.stdout).get("services", {})
    app, db = services.get("app", {}), services.get("db", {})
    checks = {
        "volume de db": any(
            v.get("source") == "db-data" and v.get("target") == "/var/lib/postgresql"
            for v in db.get("volumes", [])
        ),
        "port de app": any(
            p.get("host_ip") == "127.0.0.1"
            and str(p.get("published")) == "8000"
            and p.get("target") == 8000
            for p in app.get("ports", [])
        ),
        "dépendance de app": app.get("depends_on", {}).get("db", {}).get("condition")
        == "service_healthy",
        "mémoire de app": 0
        < int(
            app.get("deploy", {}).get("resources", {}).get("limits", {}).get("memory")
            or app.get("mem_limit")
            or 0
        )
        <= 256 * 2**20,
    }
    wrong = [name for name, ok in checks.items() if not ok]
    if wrong:
        pytest.fail(
            f"lecture par Docker Compose : attendu le contrat, obtenu des écarts sur {wrong}",
            pytrace=False,
        )
