"""Tests of P06.8 (modules/P06_servir/katas/api_checks.py): checks that catch the bugs of an API.

check_api(client) must ACCEPT a correct API (raise nothing) and REJECT each of nine buggy
versions (raise, usually an AssertionError). The APIs below validate by hand, on purpose:
they are test doubles, not a model to follow (P06.7 shows the right way, with pydantic)."""

import json

import numpy as np
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

VERSION = "test-1"

BUGS = {
    "no_length_check": "le nombre de pixels n'est pas vérifié (63 pixels : le modèle plante, 500)",
    "no_range_check": "les pixels hors de [0, 16] sont acceptés (17 donne 200)",
    "upper_bound_excluded": "la borne 16 est refusée (un pixel à 16 donne 422)",
    "first_image_only": "seule la première image du lot est prédite, puis recopiée pour toutes",
    "empty_batch_ok": "un lot vide est accepté (200 et une liste vide)",
    "no_batch_limit": "un lot de 101 images est accepté",
    "extra_fields_ok": "un champ inconnu est ignoré au lieu d'être refusé",
    "lax_types": 'un pixel écrit "3" ou true est converti au lieu d\'être refusé',
    "health_without_version": "/health ne dit pas quelle version du modèle est servie",
}


def predict_digits(X):
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 64:
        raise ValueError(f"X has {X.shape} features, but the model expects 64")
    return (X.sum(axis=1).round().astype(np.int64) % 10).tolist()


def pixel_problem(pixel, bug):
    """Why one pixel is invalid, or None."""
    if not isinstance(pixel, (int, float)) or isinstance(pixel, bool):
        if bug != "lax_types":
            return "a pixel must be a number"
        try:
            pixel = float(pixel)
        except (TypeError, ValueError):
            return "a pixel must be a number"
    if bug == "no_range_check":
        return None
    top_ok = pixel < 16 if bug == "upper_bound_excluded" else pixel <= 16
    return None if pixel >= 0 and top_ok else "pixel out of [0, 16]"


def image_problem(img, bug):
    """Why one image is invalid, or None."""
    if not isinstance(img, list):
        return "an image must be a list"
    if len(img) != 64 and bug != "no_length_check":
        return "an image needs 64 pixels"
    return next((why for why in (pixel_problem(p, bug) for p in img) if why), None)


def problem(body, bug):
    """Why body is invalid (a string), or None. Each bug switches one rule off."""
    if not isinstance(body, dict) or "images" not in body:
        return "missing field images"
    if set(body) - {"images"} and bug != "extra_fields_ok":
        return "unknown field"
    images = body["images"]
    rules = [
        (not isinstance(images, list), "images must be a list"),
        (images == [] and bug != "empty_batch_ok", "empty batch"),
        (
            isinstance(images, list) and len(images) > 100 and bug != "no_batch_limit",
            "more than 100 images",
        ),
    ]
    for broken, why in rules:
        if broken:
            return why
    return next((why for why in (image_problem(img, bug) for img in images) if why), None)


def make_api(bug=None):
    app = FastAPI()

    @app.get("/health")
    def health():
        if bug == "health_without_version":
            return {"status": "ok"}
        return {"status": "ok", "model_version": VERSION}

    @app.post("/predict")
    async def predict(request: Request):
        try:
            body = json.loads(await request.body())
        except ValueError:
            return JSONResponse({"detail": "invalid JSON"}, status_code=422)
        why = problem(body, bug)
        if why is not None:
            return JSONResponse({"detail": why}, status_code=422)
        images = [[float(p) for p in img] for img in body["images"]]
        if bug == "first_image_only" and images:
            predictions = predict_digits(images[:1]) * len(images)
        else:
            predictions = predict_digits(images) if images else []
        return {"predictions": predictions, "model_version": VERSION}

    return app


def run_checks(kata, bug):
    """None if check_api raised nothing, else the exception it raised (NotImplementedError: ⏳)."""
    client = TestClient(make_api(bug), raise_server_exceptions=False)
    try:
        kata("api_checks").check_api(client)
    except NotImplementedError:
        raise
    except Exception as exc:  # noqa: BLE001 (any failure of a check counts as a detection)
        return exc
    return None


def test_accepts_a_correct_api(kata):
    error = run_checks(kata, None)
    if error is not None:
        pytest.fail(
            f"API correcte : attendu aucune erreur de check_api, obtenu {type(error).__name__}: "
            f"{error} (une de tes vérifications est fausse ou trop stricte)",
            pytrace=False,
        )


@pytest.mark.parametrize("bug", list(BUGS))
def test_catches_the_bug(kata, bug):
    if run_checks(kata, None) is not None:
        pytest.fail(
            f"bug {bug} : attendu d'abord que check_api accepte l'API correcte, obtenu une erreur "
            "sur l'API correcte (voir test_accepts_a_correct_api)",
            pytrace=False,
        )
    if run_checks(kata, bug) is None:
        pytest.fail(
            f"API boguée ({BUGS[bug]}) : attendu une erreur de check_api, obtenu aucune : "
            "tes vérifications laissent passer ce bug",
            pytrace=False,
        )
