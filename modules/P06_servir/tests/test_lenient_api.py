"""Tests of P06.11 (modules/P06_servir/katas/lenient_api.py): refuse invalid inputs with 422.

The served model is a fake: it rejects (1) a parcel heavier than 1000 g, accepts (0) the others.
The client turns a crash of the server into a 500 response, as a real server would."""

import pytest
from fastapi.testclient import TestClient


class FakeModel:
    def __init__(self):
        self.calls = []

    def predict(self, features):
        self.calls.append(features)
        return [1 if row[0] > 1000 else 0 for row in features]


VALID = {"weight_g": 250.0, "length_mm": 300.0, "line": "B", "fragile": False}

INVALID = {
    "poids-nul": {**VALID, "weight_g": 0},
    "poids-negatif": {**VALID, "weight_g": -5.0},
    "poids-en-texte": {**VALID, "weight_g": "250"},
    "poids-booleen": {**VALID, "weight_g": True},
    "longueur-nulle": {**VALID, "length_mm": 0},
    "longueur-2001": {**VALID, "length_mm": 2001},
    "longueur-en-texte": {**VALID, "length_mm": "300"},
    "ligne-D": {**VALID, "line": "D"},
    "fragile-yes": {**VALID, "fragile": "yes"},
    "fragile-1": {**VALID, "fragile": 1},
    "fragile-absent": {k: v for k, v in VALID.items() if k != "fragile"},
    "champ-mal-ecrit": {**{k: v for k, v in VALID.items() if k != "fragile"}, "fragil": True},
}


def service(kata):
    model = FakeModel()
    client = TestClient(kata("lenient_api").create_app(model), raise_server_exceptions=False)
    return model, client


@pytest.mark.parametrize("name", list(INVALID))
def test_invalid_parcel_is_refused(kata, name):
    model, client = service(kata)
    response = client.post("/predict", json=INVALID[name])
    if response.status_code != 422:
        pytest.fail(
            f"colis invalide ({name}) : attendu le statut 422, obtenu {response.status_code}",
            pytrace=False,
        )
    if model.calls:
        pytest.fail(
            f"colis invalide ({name}) : attendu aucun appel au modèle, obtenu {len(model.calls)}",
            pytrace=False,
        )


def test_bounds_are_exact_and_valid_parcels_get_a_decision(kata):
    _, client = service(kata)
    cases = [
        ("poids de 0.1 g", {**VALID, "weight_g": 0.1}, 200, {"decision": "accept"}),
        (
            "longueur de 2000 mm (borne comprise)",
            {**VALID, "length_mm": 2000},
            200,
            {"decision": "accept"},
        ),
        (
            "colis de 1500 g, fragile",
            {**VALID, "weight_g": 1500, "fragile": True},
            200,
            {"decision": "reject"},
        ),
        ("longueur de 2000.5 mm", {**VALID, "length_mm": 2000.5}, 422, None),
        ("ligne en minuscule", {**VALID, "line": "a"}, 422, None),
    ]
    for name, payload, status, body in cases:
        response = client.post("/predict", json=payload)
        got = (response.status_code, response.json() if body is not None else None)
        if got != (status, body):
            pytest.fail(
                f"{name} : attendu le statut {status}"
                + (f" et {body}" if body else "")
                + f", obtenu le statut {response.status_code}"
                + (f" et {response.json()}" if body and response.status_code == 200 else ""),
                pytrace=False,
            )
