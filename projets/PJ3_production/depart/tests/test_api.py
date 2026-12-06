"""The API with YOUR functions inside: checked start-up, predictions, metrics, shedding (J3).

The application is provided (api.py); these tests pass once release.py (J2), limiter.py,
metrics.py and drift.py (J3) are written.
"""

import asyncio
import base64
import json

import httpx2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from tests.conftest import write_manifest
from trivision_serve import CLASSES
from trivision_serve.api import Settings, create_app


def body(image: np.ndarray) -> dict:
    return {"image": base64.b64encode(image.tobytes()).decode()}


def samples(text: str) -> dict:
    return {(s.name, tuple(sorted(s.labels.items()))): s.value
            for family in text_string_to_metric_families(text) for s in family.samples}  # fmt: skip


def predictions(text: str, status: str) -> float | None:
    key = ("trivision_http_requests_total",
           (("method", "POST"), ("route", "/predict"), ("status", status)))  # fmt: skip
    return samples(text).get(key)


def test_probes_and_version(model_folder):
    manifest = write_manifest(model_folder, "v4")
    with TestClient(create_app(Settings(model_dir=model_folder))) as client:
        assert client.get("/health/live").json() == {"status": "alive"}
        assert client.get("/health/ready").json() == {"status": "ready", "model_version": "v4"}
        assert client.get("/version").json() == manifest


def test_predict_and_bad_requests(model_folder, images):
    write_manifest(model_folder, "v4")
    with TestClient(create_app(Settings(model_dir=model_folder))) as client:
        answer = client.post("/predict", json=body(images[0]), headers={"X-Request-ID": "r1"})
        assert answer.status_code == 200
        assert answer.json()["label"] in CLASSES and answer.json()["model_version"] == "v4"
        assert 0 < answer.json()["confidence"] <= 1
        assert answer.headers["X-Model-Version"] == "v4" and answer.headers["X-Request-ID"] == "r1"
        for bad in ({"image": "%%%"}, body(images[0][:, :10])):
            refused = client.post("/predict", json=bad)
            assert refused.status_code == 422 and refused.headers["X-Model-Version"] == "v4"


@pytest.mark.parametrize("damage", ["tamper", "failed", "no manifest"])
def test_a_bad_model_folder_never_starts(model_folder, damage):
    write_manifest(model_folder, "v4", verdict="fail" if damage == "failed" else "pass")
    if damage == "tamper":
        with open(model_folder / "model.onnx", "ab") as file:
            file.write(b"\0")
    if damage == "no manifest":
        (model_folder / "manifest.json").unlink()
    with pytest.raises(RuntimeError, match="manifest"):
        create_app(Settings(model_dir=model_folder))


def test_metrics_and_drift(model_folder, images):
    write_manifest(model_folder, "v4")
    with TestClient(create_app(Settings(model_dir=model_folder))) as client:
        for i in range(100):  # the PSI is computed every 50 images, from the 100th
            assert client.post("/predict", json=body(images[i % len(images)])).status_code == 200
        text = client.get("/metrics").text
    assert predictions(text, "200") == 100
    values = samples(text)
    assert values[("trivision_model_info", (("version", "v4"),))] == 1
    psi = values[("trivision_input_psi", (("feature", "brightness"),))]
    assert psi > 1, "random images are far from the reference: the PSI must be large"


def test_injected_faults_are_counted_with_the_version(model_folder, images):
    write_manifest(model_folder, "v5")
    settings = Settings(model_dir=model_folder, fault_rate=1.0)
    with TestClient(create_app(settings), raise_server_exceptions=False) as client:
        answer = client.post("/predict", json=body(images[0]))
        assert answer.status_code == 500 and answer.headers["X-Model-Version"] == "v5"
        assert predictions(client.get("/metrics").text, "500") == 1


def test_shed_requests_are_503_and_counted_on_the_predict_route(model_folder, images):
    write_manifest(model_folder, "v6")
    settings = Settings(model_dir=model_folder, max_in_flight=2, extra_latency_ms=300)
    app = create_app(settings)
    payload = json.dumps(body(images[0]))

    async def burst() -> tuple[list[int], str, str]:
        async with app.router.lifespan_context(app):  # loads the model, as uvicorn would
            transport = httpx2.ASGITransport(app=app)
            async with httpx2.AsyncClient(transport=transport, base_url="http://t") as client:
                headers = {"Content-Type": "application/json"}
                answers = await asyncio.gather(
                    *(client.post("/predict", content=payload, headers=headers) for _ in range(6))
                )
                ready = (await client.get("/health/ready")).status_code
                text = (await client.get("/metrics")).text
        codes = sorted(a.status_code for a in answers)
        shed = next(a for a in answers if a.status_code == 503)
        return codes, f"{ready} {shed.headers['X-Model-Version']}", text

    codes, other, text = asyncio.run(burst())
    assert codes == [200, 200, 503, 503, 503, 503]
    assert other == "200 v6", "probes are never shed, and a 503 says its version"
    assert predictions(text, "503") == 4 and predictions(text, "200") == 2
    assert samples(text)[("trivision_in_flight", ())] == 0
