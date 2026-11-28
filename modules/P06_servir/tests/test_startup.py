"""Tests of P06.10 (modules/P06_servir/katas/startup.py): load the model once, at startup.

A counting loader stands for the real one (which reads the model file exported from MLflow).
`with TestClient(app) as client:` runs the lifespan of the application, like a real server."""

import pytest
from fastapi.testclient import TestClient


class CountingLoader:
    def __init__(self, version="v-test", error=None):
        self.version, self.error, self.calls = version, error, 0
        self.model = object()

    def __call__(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.model, self.version


def test_loaded_once_at_startup(kata):
    loader = CountingLoader()
    app = kata("startup").create_app(loader)
    if loader.calls != 0:
        pytest.fail(
            f"chargements après create_app, avant le démarrage : attendu 0, obtenu {loader.calls} "
            "(le chargement doit se faire au démarrage du serveur, pas à la création de l'app)",
            pytrace=False,
        )
    with TestClient(app) as client:
        if loader.calls != 1:
            pytest.fail(
                f"chargements au démarrage, avant la première requête : attendu 1, obtenu "
                f"{loader.calls}",
                pytrace=False,
            )
        for _ in range(5):
            client.get("/health")
        if loader.calls != 1:
            pytest.fail(
                f"chargements après 5 requêtes : attendu toujours 1, obtenu {loader.calls}",
                pytrace=False,
            )


def test_health_reports_the_version(kata):
    app = kata("startup").create_app(CountingLoader(version="trivision-digits/7"))
    with TestClient(app) as client:
        response = client.get("/health")
    expected = (200, {"status": "ok", "model_version": "trivision-digits/7"})
    got = (response.status_code, response.json())
    if got != expected:
        pytest.fail(f"GET /health : attendu {expected}, obtenu {got}", pytrace=False)
    if app.title != "TriVision digits":
        pytest.fail(
            f"titre de l'application : attendu 'TriVision digits', obtenu {app.title!r}",
            pytrace=False,
        )


def test_model_is_kept_in_the_app_state(kata):
    loader = CountingLoader()
    app = kata("startup").create_app(loader)
    with TestClient(app):
        got = getattr(app.state, "model", None), getattr(app.state, "model_version", None)
    if got[0] is not loader.model or got[1] != loader.version:
        pytest.fail(
            "app.state après le démarrage : attendu model = l'objet renvoyé par le loader et "
            f"model_version = {loader.version!r}, obtenu model = {got[0]!r}, "
            f"model_version = {got[1]!r}",
            pytrace=False,
        )


def test_two_apps_keep_their_own_model(kata):
    create_app = kata("startup").create_app
    first, second = create_app(CountingLoader("a")), create_app(CountingLoader("b"))
    with TestClient(first) as c1, TestClient(second) as c2:
        got = (
            c1.get("/health").json().get("model_version"),
            c2.get("/health").json().get("model_version"),
        )
    if got != ("a", "b"):
        pytest.fail(
            f"deux applications, versions 'a' et 'b' : attendu ('a', 'b'), obtenu {got} "
            "(un état global partagé ?)",
            pytrace=False,
        )


def test_failing_loader_stops_the_startup(kata, expect_error):
    app = kata("startup").create_app(CountingLoader(error=RuntimeError("model file not found")))

    def start():
        with TestClient(app) as client:
            return f"un serveur démarré (GET /health : {client.get('/health').status_code})"

    expect_error(RuntimeError, start, "démarrage avec un loader qui échoue")
