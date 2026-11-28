"""Tests of P06.7 (modules/P06_servir/katas/predict_api.py): the /predict endpoint and its schema.

The router is mounted on a fresh FastAPI application whose state holds a fake model: it
predicts, for each image, the sum of its 64 pixels rounded to an integer, modulo 10."""

import inspect

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

VERSION = "test-1"


class FakeModel:
    """Predicts round(sum of the pixels) % 10; refuses a wrong shape, like scikit-learn."""

    def __init__(self):
        self.calls = []

    def predict(self, X):
        X = np.asarray(X)
        if X.ndim != 2 or X.shape[1] != 64:
            raise ValueError(f"X has {X.shape} features, but the model expects 64")
        self.calls.append(X.shape)
        return X.sum(axis=1).round().astype(np.int64) % 10


def image(total):
    pixels, remaining = [0.0] * 64, total
    for i in range(64):
        pixels[i] = min(16.0, remaining)
        remaining -= pixels[i]
        if remaining <= 0:
            break
    return pixels


@pytest.fixture
def api(kata):
    m = kata("predict_api")
    app = FastAPI()
    app.state.model = FakeModel()
    app.state.model_version = VERSION
    app.include_router(m.router)
    return m, app, TestClient(app)


def post(client, payload, what):
    """POST /predict; a crash of YOUR endpoint is reported as such (NotImplementedError: ⏳)."""
    try:
        return client.post("/predict", json=payload)
    except NotImplementedError:
        raise
    except Exception as exc:  # noqa: BLE001 (any crash of the endpoint is the answer)
        pytest.fail(
            f"{what} : attendu une réponse HTTP, obtenu une exception {type(exc).__name__} levée "
            f"par ton endpoint ({exc})",
            pytrace=False,
        )


def test_valid_batch(api):
    _, app, client = api
    response = post(client, {"images": [image(t) for t in (0, 3, 17, 40)]}, "lot valide")
    if response.status_code != 200:
        pytest.fail(
            f"lot valide de 4 images : attendu le statut 200, obtenu {response.status_code} "
            f"({response.text[:200]})",
            pytrace=False,
        )
    body = response.json()
    expected = {"predictions": [0, 3, 7, 0], "model_version": VERSION}
    if body != expected:
        pytest.fail(f"réponse du lot valide : attendu {expected}, obtenu {body}", pytrace=False)
    calls = app.state.model.calls
    if calls != [(4, 64)]:
        pytest.fail(
            f"appels au modèle pour un lot de 4 images : attendu un seul appel sur un tableau "
            f"(4, 64), obtenu {calls}",
            pytrace=False,
        )


def test_predictions_are_json_integers(api):
    _, _, client = api
    response = post(client, {"images": [image(3), image(5)]}, "lot valide")
    predictions = response.json().get("predictions")
    if not (isinstance(predictions, list) and all(type(p) is int for p in predictions)):
        pytest.fail(
            f'type des prédictions dans le JSON : attendu des entiers (3, et non 3.0 ni "3"), '
            f"obtenu {predictions!r}",
            pytrace=False,
        )


def test_limits_are_inclusive(api):
    _, _, client = api
    cases = {
        "pixels 0 et 16 (bornes comprises)": ({"images": [[16.0] + [0.0] * 63]}, [6]),
        "pixels écrits en entiers (16, 0…)": ({"images": [[16] + [0] * 63]}, [6]),
        "lot d'exactement 100 images": ({"images": [image(1)] * 100}, [1] * 100),
    }
    for name, (payload, predictions) in cases.items():
        response = post(client, payload, name)
        got = (response.status_code, response.json().get("predictions"))
        if got != (200, predictions):
            shown = predictions if len(predictions) < 5 else f"[1] * {len(predictions)}"
            pytest.fail(
                f"{name} : attendu le statut 200 et les prédictions {shown}, obtenu le statut "
                f"{response.status_code}",
                pytrace=False,
            )


VALID = image(3)
INVALID = {
    "63-pixels": {"images": [VALID[:-1]]},
    "65-pixels": {"images": [[*VALID, 0.0]]},
    "pixel-16.5": {"images": [[16.5] + VALID[1:]]},
    "pixel-negatif": {"images": [[-1.0] + VALID[1:]]},
    "pixel-texte": {"images": [["3"] + VALID[1:]]},
    "pixel-booleen": {"images": [[True] + VALID[1:]]},
    "pixel-null": {"images": [[None] + VALID[1:]]},
    "lot-vide": {"images": []},
    "101-images": {"images": [VALID] * 101},
    "champ-inconnu": {"images": [VALID], "threshold": 0.5},
    "champ-absent": {},
}


@pytest.mark.parametrize("name", list(INVALID))
def test_invalid_body_is_refused(api, name):
    _, app, client = api
    response = post(client, INVALID[name], f"corps invalide ({name})")
    if response.status_code != 422:
        pytest.fail(
            f"corps invalide ({name}) : attendu le statut 422, obtenu {response.status_code}",
            pytrace=False,
        )
    if app.state.model.calls:
        pytest.fail(
            f"corps invalide ({name}) : attendu aucun appel au modèle, obtenu "
            f"{app.state.model.calls}",
            pytrace=False,
        )


def test_openapi_documents_the_schema(api):
    _, _, client = api
    post(client, {"images": [VALID]}, "lot valide")  # the endpoint must exist first
    schemas = client.get("/openapi.json").json().get("components", {}).get("schemas", {})
    missing = [name for name in ("PredictRequest", "PredictResponse") if name not in schemas]
    if missing:
        pytest.fail(
            f"schémas dans /openapi.json : attendu PredictRequest et PredictResponse, obtenu "
            f"{sorted(schemas)}",
            pytrace=False,
        )
    images = schemas["PredictRequest"].get("properties", {}).get("images", {})
    one_image = images.get("items", {})
    pixel = one_image.get("items", {})
    got = {
        "lot": (images.get("minItems"), images.get("maxItems")),
        "image": (one_image.get("minItems"), one_image.get("maxItems")),
        "pixel": (pixel.get("minimum"), pixel.get("maximum")),
        "champs en trop refusés": schemas["PredictRequest"].get("additionalProperties"),
    }
    expected = {
        "lot": (1, 100),
        "image": (64, 64),
        "pixel": (0, 16),
        "champs en trop refusés": False,
    }
    if got != expected:
        pytest.fail(
            f"contraintes documentées de PredictRequest : attendu {expected}, obtenu {got}",
            pytrace=False,
        )


def test_endpoint_is_a_plain_function(api):
    m, _, client = api
    post(client, {"images": [VALID]}, "lot valide")
    endpoints = [r.endpoint for r in m.router.routes if getattr(r, "path", None) == "/predict"]
    if not endpoints or inspect.iscoroutinefunction(endpoints[0]):
        pytest.fail(
            "endpoint /predict : attendu une fonction `def` (exécutée dans un thread), obtenu "
            + ("aucune route /predict" if not endpoints else "une fonction `async def`"),
            pytrace=False,
        )
