import shutil

import pytest
from fastapi.testclient import TestClient

from maintenance.api import MAX_BATCH, create_app

READING = {
    "type": "M",
    "air_temperature_k": 298.1,
    "process_temperature_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0,
}


@pytest.fixture(scope="module")
def client(model_dir):
    with TestClient(create_app(model_dir)) as c:  # `with` runs the lifespan (loads the model)
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_version"] == "pj1-maintenance/7"
    assert 0 < body["threshold"] < 1


def test_predict_a_batch(client):
    worn = {**READING, "torque_nm": 70.0, "tool_wear_min": 240}
    response = client.post("/predict", json={"readings": [READING, worn]})
    assert response.status_code == 200
    body = response.json()
    assert body["model_version"] == "pj1-maintenance/7"
    first, second = body["predictions"]
    assert first["failure_score"] < second["failure_score"]
    for p in body["predictions"]:
        assert p["maintenance_needed"] == (p["failure_score"] >= body["threshold"])


@pytest.mark.parametrize(
    "batch",
    [
        [],
        [READING] * (MAX_BATCH + 1),
        [{**READING, "torque_nm": -5}],
        [{**READING, "torque_nm": "42.8"}],  # a string is not a number (strict)
        [{**READING, "type": "X"}],
        [{**READING, "machine": "A3"}],  # unknown field
        [{k: v for k, v in READING.items() if k != "tool_wear_min"}],
    ],
    ids=["empty", "too-many", "negative", "string", "bad-type", "extra-field", "missing"],
)
def test_invalid_requests_are_refused(client, batch):
    assert client.post("/predict", json={"readings": batch}).status_code == 422


def test_model_from_another_sklearn_is_refused(model_dir, tmp_path):
    copy = tmp_path / "model"
    shutil.copytree(model_dir, copy)
    mlmodel = copy / "MLmodel"
    mlmodel.write_text(mlmodel.read_text().replace("sklearn_version: ", "sklearn_version: 0.0"))
    with pytest.raises(RuntimeError, match="scikit-learn"), TestClient(create_app(copy)):
        pass
