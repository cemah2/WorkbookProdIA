"""Tests of the kata P12.8: a FastAPI application instrumented for Prometheus.

Oracle: the parser of the Prometheus text format (``prometheus_client.parser``), which
reads /metrics as Prometheus would.
"""

import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client import CollectorRegistry
from prometheus_client.parser import text_string_to_metric_families


def fail(message: str) -> None:
    pytest.fail(message, pytrace=False)


def make_app(kata, version: str = "v2"):
    """A small service, instrumented by the kata, with the routes the tests need."""
    module = kata("metrics")
    app = FastAPI()
    registry = CollectorRegistry()
    metrics = module.instrument(app, registry, model_version=version)

    @app.get("/health")
    def health() -> dict:
        return {"ok": True}

    @app.get("/items/{item_id}")
    def item(item_id: int) -> dict:
        return {"id": item_id}

    @app.post("/predict")
    def predict() -> dict:
        metrics.predictions.labels(label="glass").inc()
        metrics.confidence.observe(0.92)
        return {"label": "glass"}

    @app.get("/slow")
    def slow() -> dict:
        time.sleep(0.03)
        return {}

    @app.get("/boom")
    def boom() -> dict:
        raise RuntimeError("boom")

    return module, TestClient(app, raise_server_exceptions=False)


def scrape(client) -> dict[tuple[str, tuple], float]:
    """{(sample name, sorted labels): value} read from GET /metrics."""
    response = client.get("/metrics")
    if response.status_code != 200:
        fail(f"GET /metrics : attendu le statut 200, obtenu {response.status_code}")
    samples = {}
    for family in text_string_to_metric_families(response.text):
        for s in family.samples:
            samples[(s.name, tuple(sorted(s.labels.items())))] = s.value
    return samples


def value(samples, name, **labels) -> float | None:
    return samples.get((name, tuple(sorted(labels.items()))))


def test_counts_requests_by_route_and_status(kata):
    _, client = make_app(kata)
    for _ in range(3):
        client.get("/health")
    client.post("/predict")
    client.post("/predict")
    samples = scrape(client)
    for labels, want in ((("GET", "/health", "200"), 3), (("POST", "/predict", "200"), 2)):
        method, route, status = labels
        got = value(
            samples, "trivision_http_requests_total", method=method, route=route, status=status
        )
        if got != want:
            fail(
                f"trivision_http_requests_total{{method={method}, route={route}, "
                f"status={status}}} : attendu {want}, obtenu {got}"
            )


def test_route_is_the_template_not_the_url(kata):
    _, client = make_app(kata)
    client.get("/items/1")
    client.get("/items/2")
    samples = scrape(client)
    got = value(
        samples,
        "trivision_http_requests_total",
        method="GET",
        route="/items/{item_id}",
        status="200",
    )
    raw = [k for k in samples if any(v in ("/items/1", "/items/2") for _, v in k[1])]
    if got != 2 or raw:
        fail(
            f'route de /items/1 et /items/2 : attendu une seule série route="/items/{{item_id}}" '
            f"qui vaut 2, obtenu {got} (séries avec l'URL brute : {len(raw)}) ; lis le gabarit "
            "de la route dans request.scope"
        )


def test_unmatched_and_failing_requests(kata):
    _, client = make_app(kata)
    if client.get("/nothing-here").status_code != 404:
        fail("GET /nothing-here : attendu 404")
    if client.get("/boom").status_code != 500:
        fail("GET /boom (l'endpoint lève une exception) : attendu la réponse 500")
    samples = scrape(client)
    checks = (
        ({"method": "GET", "route": "unmatched", "status": "404"}, "une route inconnue"),
        ({"method": "GET", "route": "/boom", "status": "500"}, "une exception de l'endpoint"),
    )
    for labels, what in checks:
        got = value(samples, "trivision_http_requests_total", **labels)
        if got != 1:
            fail(f"{what} : attendu trivision_http_requests_total{labels} = 1, obtenu {got}")


def test_latency_histogram(kata):
    module, client = make_app(kata)
    client.get("/slow")
    client.get("/health")
    samples = scrape(client)
    count = value(
        samples, "trivision_http_request_duration_seconds_count", method="GET", route="/slow"
    )
    if count != 1:
        fail(
            f"trivision_http_request_duration_seconds_count{{GET, /slow}} : attendu 1, "
            f"obtenu {count}"
        )
    buckets = sorted(
        float(dict(k[1])["le"])
        for k in samples
        if k[0] == "trivision_http_request_duration_seconds_bucket"
        and dict(k[1]).get("route") == "/slow"
    )
    want = sorted([*module.LATENCY_BUCKETS, float("inf")])
    if buckets != want:
        fail(f"seuils de l'histogramme : attendu {want}, obtenu {buckets}")
    fast = value(
        samples,
        "trivision_http_request_duration_seconds_bucket",
        method="GET",
        route="/slow",
        le="0.025",
    )
    total = value(
        samples, "trivision_http_request_duration_seconds_sum", method="GET", route="/slow"
    )
    if fast != 0 or total is None or total < 0.03:
        fail(
            f"durée de /slow (30 ms au moins) : attendu 0 dans le seau le=0.025 et une somme "
            f">= 0.03 s, obtenu {fast} et {total} ; en secondes ?"
        )


def test_metrics_route_is_not_counted_and_has_the_right_type(kata):
    _, client = make_app(kata)
    client.get("/metrics")
    response = client.get("/metrics")
    kind = response.headers.get("content-type", "")
    if not kind.startswith("text/plain"):
        fail(f"type de /metrics : attendu CONTENT_TYPE_LATEST (text/plain…), obtenu {kind!r}")
    counted = [
        k
        for k in scrape(client)
        if k[0] == "trivision_http_requests_total" and dict(k[1]).get("route") == "/metrics"
    ]
    if counted:
        fail(f"les lectures de /metrics : attendu aucune série, obtenu {counted}")


def test_model_info_and_prediction_metrics(kata):
    _, client = make_app(kata, version="v7")
    client.post("/predict")
    samples = scrape(client)
    checks = (
        (
            value(samples, "trivision_model_info", version="v7"),
            1,
            "trivision_model_info{version=v7}",
        ),
        (
            value(samples, "trivision_predictions_total", label="glass"),
            1,
            "trivision_predictions_total{label=glass}",
        ),
        (
            value(samples, "trivision_prediction_confidence_count"),
            1,
            "trivision_prediction_confidence_count",
        ),
    )
    for got, want, name in checks:
        if got != want:
            fail(f"{name} : attendu {want}, obtenu {got}")


def test_two_apps_do_not_collide(kata):
    """Each app has its own registry: creating two must not raise 'Duplicated timeseries'."""
    try:
        _, first = make_app(kata)
        _, second = make_app(kata)
    except ValueError as error:
        fail(
            f"deux applications dans le même processus : attendu aucune erreur, obtenu "
            f"{error} ; registry=registry pour chaque métrique ?"
        )
    first.get("/health")
    got = value(
        scrape(second), "trivision_http_requests_total", method="GET", route="/health", status="200"
    )
    if got is not None:
        fail(f"la deuxième application : attendu aucune requête comptée, obtenu {got}")
