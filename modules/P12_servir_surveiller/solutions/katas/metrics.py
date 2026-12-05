"""P12 · Instrument an API for Prometheus (P12.8).

Prometheus reads, every few seconds, a text page ``GET /metrics`` that the service writes:
counters, gauges and histograms, each with labels. This kata adds that page to a FastAPI
application, and the metrics every model service needs: requests, errors, latency, and
what the model predicts. The lab's API (``api/app.py``) is instrumented with YOUR code.

Run the tests:
    python -m pytest modules/P12_servir_surveiller/tests/test_metrics.py -q
"""

import time
from dataclasses import dataclass

from fastapi import FastAPI, Request, Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

# Provided: the upper bounds of the histogram buckets, in seconds (+Inf is added by the
# client library). Chosen around the latency budget of TriVision (a few ms to 1 s).
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)
# Provided: buckets for the confidence of the model (the largest softmax probability).
CONFIDENCE_BUCKETS = (0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99)


@dataclass
class Metrics:
    """The metric objects created by ``instrument``, for the endpoints to update."""

    requests: Counter
    latency: Histogram
    predictions: Counter
    confidence: Histogram
    model_info: Gauge


def instrument(app: FastAPI, registry: CollectorRegistry, *, model_version: str) -> Metrics:
    """Create the metrics of the service in ``registry``, measure every request of ``app``,
    and add the route ``GET /metrics``. Return the metric objects.

    Metrics (as exposed on /metrics; a Counter named ``x`` is exposed as ``x_total``):
    - ``trivision_http_requests_total{method, route, status}`` (Counter): one per request;
    - ``trivision_http_request_duration_seconds{method, route}`` (Histogram, buckets
      ``LATENCY_BUCKETS``): the duration of each request, measured with
      ``time.perf_counter`` around the whole handling, in seconds;
    - ``trivision_predictions_total{label}`` (Counter) and
      ``trivision_prediction_confidence`` (Histogram, buckets ``CONFIDENCE_BUCKETS``, no
      label): created here, updated by the prediction endpoint (``metrics.predictions``,
      ``metrics.confidence``);
    - ``trivision_model_info{version}`` (Gauge): set to 1 with ``version=model_version``.

    Labels of the request metrics:
    - ``method``: the HTTP method (``"GET"``, ``"POST"``);
    - ``route``: the path TEMPLATE of the matched route (``"/items/{item_id}"``, read from
      ``request.scope["route"].path`` after the request is handled), or ``"unmatched"``
      when no route matched; NEVER the raw URL (``/items/1``, ``/items/2``... would create
      one time series per value: a cardinality explosion);
    - ``status``: the status code of the response, as a string (``"200"``); if the endpoint
      raises an exception, the request is counted with ``"500"`` and the exception is
      raised again (the server turns it into a 500 response).

    Requests to ``GET /metrics`` itself are not counted. The route returns
    ``generate_latest(registry)`` with the media type ``CONTENT_TYPE_LATEST``.

    Use ``registry`` for every metric (``registry=registry``), never the global default
    registry: two applications in the same process (the tests) must not collide.
    """
    metrics = Metrics(
        requests=Counter(
            "trivision_http_requests",
            "HTTP requests handled, by method, route template and status code.",
            ["method", "route", "status"],
            registry=registry,
        ),
        latency=Histogram(
            "trivision_http_request_duration_seconds",
            "Time to handle a request, in seconds.",
            ["method", "route"],
            buckets=LATENCY_BUCKETS,
            registry=registry,
        ),
        predictions=Counter(
            "trivision_predictions",
            "Predictions returned, by predicted class.",
            ["label"],
            registry=registry,
        ),
        confidence=Histogram(
            "trivision_prediction_confidence",
            "Largest softmax probability of each prediction.",
            buckets=CONFIDENCE_BUCKETS,
            registry=registry,
        ),
        model_info=Gauge(
            "trivision_model_info",
            "Version of the served model (the value is always 1).",
            ["version"],
            registry=registry,
        ),
    )
    metrics.model_info.labels(version=model_version).set(1)

    @app.middleware("http")
    async def measure(request: Request, call_next):
        if request.url.path == "/metrics":
            return await call_next(request)
        started = time.perf_counter()
        status = "500"  # unless the endpoint returns a response
        try:
            response = await call_next(request)
            status = str(response.status_code)
            return response
        finally:
            route = request.scope.get("route")
            template = getattr(route, "path", None) or "unmatched"
            labels = {"method": request.method, "route": template}
            metrics.requests.labels(**labels, status=status).inc()
            metrics.latency.labels(**labels).observe(time.perf_counter() - started)

    @app.get("/metrics", include_in_schema=False)
    def expose() -> Response:
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)

    return metrics
