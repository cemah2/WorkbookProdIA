"""Your katas P12.8 (metrics.py) and P12.7 (psi, drift.py), copied into the project (J3).

Oracles: the parser of the Prometheus text format, and a PSI computed here independently.
"""

import math

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry
from prometheus_client.parser import text_string_to_metric_families

from trivision_serve.drift import psi
from trivision_serve.metrics import instrument


def make_client(version: str = "v7") -> TestClient:
    app = FastAPI()
    metrics = instrument(app, CollectorRegistry(), model_version=version)

    @app.get("/items/{item_id}")
    def item(item_id: int) -> dict:
        return {"id": item_id}

    @app.post("/predict")
    def predict() -> dict:
        metrics.predictions.labels(label="glass").inc()
        metrics.confidence.observe(0.92)
        return {"label": "glass"}

    @app.get("/boom")
    def boom() -> dict:
        raise RuntimeError("boom")

    return TestClient(app, raise_server_exceptions=False)


def scrape(client: TestClient) -> dict:
    """{(sample name, sorted labels): value}, as Prometheus would read GET /metrics."""
    response = client.get("/metrics")
    assert response.status_code == 200
    return {(s.name, tuple(sorted(s.labels.items()))): s.value
            for family in text_string_to_metric_families(response.text)
            for s in family.samples}  # fmt: skip


def value(samples: dict, name: str, **labels) -> float | None:
    return samples.get((name, tuple(sorted(labels.items()))))


def test_requests_by_route_template_and_status():
    client = make_client()
    client.get("/items/1")
    client.get("/items/2")
    client.post("/predict")
    client.get("/boom")
    client.get("/nowhere")
    samples = scrape(client)
    count = "trivision_http_requests_total"
    assert value(samples, count, method="GET", route="/items/{item_id}", status="200") == 2
    assert value(samples, count, method="POST", route="/predict", status="200") == 1
    assert value(samples, count, method="GET", route="/boom", status="500") == 1
    assert value(samples, count, method="GET", route="unmatched", status="404") == 1
    assert not any(route == "/metrics" for key in samples for _, route in key[1])


def test_latency_predictions_confidence_and_version():
    client = make_client("v7")
    client.post("/predict")
    samples = scrape(client)
    buckets = "trivision_http_request_duration_seconds_bucket"
    assert value(samples, buckets, method="POST", route="/predict", le="+Inf") == 1
    assert value(samples, buckets, method="POST", route="/predict", le="0.05") is not None
    assert value(samples, "trivision_predictions_total", label="glass") == 1
    assert value(samples, "trivision_prediction_confidence_bucket", le="0.95") == 1
    assert value(samples, "trivision_model_info", version="v7") == 1


def oracle_psi(reference, current, bins=10, eps=1e-4) -> float:
    edges = np.unique(np.quantile(reference, np.arange(1, bins) / bins))

    def shares(x):
        index = (np.asarray(x, float)[:, None] >= edges[None, :]).sum(axis=1)
        return np.maximum(np.bincount(index, minlength=edges.size + 1) / len(x), eps)

    p, q = shares(reference), shares(current)
    return float(np.sum((q - p) * np.log(q / p)))


@pytest.mark.parametrize("shift", [0.0, 0.3, 1.5])
def test_psi_matches_the_oracle(shift):
    rng = np.random.default_rng(int(shift * 10))
    reference, current = rng.normal(size=3000), rng.normal(loc=shift, size=400)
    got = psi(reference, current)
    assert isinstance(got, float)
    assert math.isclose(got, oracle_psi(reference, current), rel_tol=1e-9, abs_tol=1e-12)


def test_psi_identical_and_invalid_inputs():
    x = np.linspace(0, 1, 500)
    assert psi(x, x) == pytest.approx(0.0, abs=1e-12)
    for bad in (([], x), (x, []), (x, [0.5, np.nan])):
        with pytest.raises(ValueError):
            psi(*bad)
    with pytest.raises(ValueError):
        psi(x, x, bins=1)
