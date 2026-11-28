"""Tests of P06.12 (modules/P06_servir/katas/slow_api.py): load the model once, not per request.

A small logistic regression, saved with skops in a temporary folder, stands for the forest.
The provided load_model is wrapped to count how many times the file is read."""

import inspect

import pytest
import skops.io as sio
from fastapi.testclient import TestClient
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression

# SciPy 1.16 warns about an option scikit-learn 1.6 passes to L-BFGS-B: not our concern here.
pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")


@pytest.fixture(scope="module")
def saved_model(tmp_path_factory):
    X, y = load_digits(return_X_y=True)
    model = LogisticRegression(max_iter=300).fit(X[:300], y[:300])
    path = tmp_path_factory.mktemp("model") / "model.skops"
    sio.dump(model, path)
    return path, model, X[300:310]


@pytest.fixture
def counted(kata, monkeypatch):
    m = kata("slow_api")
    original = m.load_model
    calls = []

    def counting_load_model(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(m, "load_model", counting_load_model)
    return m, calls


def test_model_read_once_before_the_first_request(counted, saved_model):
    m, calls = counted
    path, _, X = saved_model
    with TestClient(m.create_app(path)) as client:
        before = len(calls)
        if before != 1:
            pytest.fail(
                f"lectures du fichier au démarrage, avant la première requête : attendu 1, obtenu "
                f"{before}"
                + (
                    " (le modèle est-il lu au démarrage, dans la lifespan, par la fonction "
                    "load_model fournie ?)"
                    if before == 0
                    else ""
                ),
                pytrace=False,
            )
        for _ in range(10):
            client.post("/predict", json={"images": X[:1].tolist()})
        if len(calls) != 1:
            pytest.fail(
                f"lectures du fichier après 10 requêtes : attendu toujours 1, obtenu {len(calls)}",
                pytrace=False,
            )


def test_predict_is_a_plain_function_and_still_correct(counted, saved_model):
    m, _ = counted
    path, model, X = saved_model
    app = m.create_app(path)
    with TestClient(app) as client:
        response = client.post("/predict", json={"images": X.tolist()})
    expected = {"predictions": [int(c) for c in model.predict(X)]}
    if response.status_code != 200 or response.json() != expected:
        pytest.fail(
            f"prédictions de 10 images : attendu {expected}, obtenu le statut "
            f"{response.status_code} et {response.text[:200]}",
            pytrace=False,
        )
    endpoints = [r.endpoint for r in app.routes if getattr(r, "path", None) == "/predict"]
    if not endpoints or inspect.iscoroutinefunction(endpoints[0]):
        pytest.fail(
            "endpoint /predict : attendu une fonction `def` (le calcul du modèle ne doit pas "
            "bloquer la boucle d'événements), obtenu "
            + ("aucune route /predict" if not endpoints else "une fonction `async def`"),
            pytrace=False,
        )
