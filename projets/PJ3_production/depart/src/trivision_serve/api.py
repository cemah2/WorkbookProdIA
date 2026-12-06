"""The TriVision API: ONNX Runtime behind FastAPI, checked, observable, protected (J3).

    uv run uvicorn trivision_serve.api:create_app_from_env --factory --port 8080

(``--factory``: uvicorn calls the function to build the application, instead of importing a
ready-made ``app``: importing this module has no side effect, and the tests build an
application per test with ``create_app``.)

The API of P12, grown up for the project:
- the MODEL FOLDER (``TRIVISION_MODEL_DIR``) holds ``model.onnx``, ``reference.npz`` and
  ``manifest.json``; at start-up, YOUR ``verify_artifacts`` (release.py) checks the files
  against the manifest, and the application refuses to start if anything is wrong (a
  tampered file, a model that failed the gate): the pod never becomes ready, and the
  rollout stops;
- the version comes from the manifest, nowhere else: the header ``X-Model-Version``, the
  metric ``trivision_model_info`` and ``GET /version`` cannot disagree with the files;
- ``POST /predict``: ``{"image": base64 of the 36 864 raw bytes (uint8, 3 x 96 x 128)}`` ->
  ``{"label", "confidence", "model_version"}``, protected by YOUR load shedding
  (limiter.py) when ``TRIVISION_MAX_IN_FLIGHT`` > 0;
- ``GET /health/live``, ``GET /health/ready``: the probes of Kubernetes, never shed;
- ``GET /metrics``: YOUR kata P12.8 (metrics.py), the drift of the inputs (YOUR psi,
  drift.py), and ``trivision_in_flight``, the requests being handled;
- one JSON line per prediction on stdout, with the pod's name (``POD_NAME``, given by
  Kubernetes) and a request id.

Settings, by environment variables (same image, other settings):
    TRIVISION_MODEL_DIR          /app/model
    TRIVISION_THREADS            2     ONNX Runtime threads (the budget's ``threads``)
    TRIVISION_MAX_IN_FLIGHT      0     requests in flight before shedding; 0: no shedding
    TRIVISION_FAULT_RATE         0     share of requests that fail on purpose (game day)
    TRIVISION_EXTRA_LATENCY_MS   0     milliseconds added to each prediction (game day)
    POD_NAME                     -     the name of the pod, for the logs
"""

import asyncio
import base64
import binascii
import collections
import json
import logging
import os
import random
import sys
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Request, Response
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import JSONResponse
from prometheus_client import CollectorRegistry, Gauge
from pydantic import BaseModel
from starlette.exceptions import HTTPException as StarletteHTTPException

from trivision_serve import CLASSES, SHAPE
from trivision_serve.drift import psi
from trivision_serve.features import FEATURES, image_features
from trivision_serve.limiter import InFlightLimiter
from trivision_serve.metrics import instrument
from trivision_serve.release import verify_artifacts

WINDOW, EVERY = 200, 50  # drift: the last 200 images, recomputed every 50


@dataclass(frozen=True)
class Settings:
    model_dir: Path = Path("/app/model")
    threads: int = 2
    max_in_flight: int = 0
    fault_rate: float = 0.0
    extra_latency_ms: float = 0.0
    pod: str = "-"

    @classmethod
    def from_env(cls) -> "Settings":
        env = os.environ.get
        return cls(
            model_dir=Path(env("TRIVISION_MODEL_DIR", "/app/model")),
            threads=int(env("TRIVISION_THREADS", "2")),
            max_in_flight=int(env("TRIVISION_MAX_IN_FLIGHT", "0")),
            fault_rate=float(env("TRIVISION_FAULT_RATE", "0")),
            extra_latency_ms=float(env("TRIVISION_EXTRA_LATENCY_MS", "0")),
            pod=env("POD_NAME", "-"),
        )


class JsonFormatter(logging.Formatter):
    """One JSON object per line: the fields of ``extra={"fields": {...}}`` and the basics."""

    def format(self, record: logging.LogRecord) -> str:
        line = {"ts": round(record.created, 3), "level": record.levelname,
                "event": record.getMessage()}  # fmt: skip
        line.update(getattr(record, "fields", {}))
        return json.dumps(line)


log = logging.getLogger("trivision")
if not log.handlers:
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())
    log.addHandler(handler)
log.setLevel(logging.INFO)
log.propagate = False


def read_manifest(model_dir: Path) -> dict:
    """The manifest of the model folder, after YOUR verify_artifacts found nothing wrong."""
    path = model_dir / "manifest.json"
    if not path.is_file():
        raise RuntimeError(f"{path} is missing: a model folder ships with its manifest")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    problems = verify_artifacts(manifest, model_dir)
    if problems:
        log.error("model folder rejected", extra={"fields": {"problems": problems}})
        raise RuntimeError(f"{model_dir} does not match its manifest: " + "; ".join(problems))
    return manifest


class Model:
    """The ONNX Runtime session, and the probabilities of a batch of images."""

    def __init__(self, path: Path, threads: int) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def predict(self, images: np.ndarray) -> np.ndarray:
        logits = self.session.run(None, {self.input: images})[0]
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return exp / exp.sum(axis=1, keepdims=True)


class DriftMonitor:
    """The features of the last ``WINDOW`` images, compared with the training reference."""

    def __init__(self, reference_path: Path, gauge: Gauge) -> None:
        with np.load(reference_path) as data:
            self.reference = {name: data[name] for name in FEATURES}
        self.window = {name: collections.deque(maxlen=WINDOW) for name in FEATURES}
        self.gauge, self.seen = gauge, 0

    def add(self, image: np.ndarray) -> None:
        for name, values in image_features(image[None]).items():
            self.window[name].append(float(values[0]))
        self.seen += 1
        if self.seen % EVERY == 0 and self.seen >= WINDOW // 2:
            for name in FEATURES:
                value = psi(self.reference[name], np.asarray(self.window[name]))
                self.gauge.labels(feature=name).set(value)


class PredictRequest(BaseModel):
    image: str  # base64 of the raw uint8 pixels, channels first (3, 96, 128)


def create_app(settings: Settings) -> FastAPI:
    """One application, with its own model, metrics registry and limiter."""
    manifest = read_manifest(settings.model_dir)  # before anything else: refuse to start
    version = manifest["version"]
    state: dict = {}
    limiter = InFlightLimiter(settings.max_in_flight) if settings.max_in_flight > 0 else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        started = time.perf_counter()
        state["model"] = Model(settings.model_dir / "model.onnx", settings.threads)
        log.info("model loaded", extra={"fields": {
            "model_version": version, "pod": settings.pod, "threads": settings.threads,
            "max_in_flight": settings.max_in_flight,
            "seconds": round(time.perf_counter() - started, 2)}})  # fmt: skip
        yield
        state.clear()

    app = FastAPI(title="TriVision API", lifespan=lifespan)
    registry = CollectorRegistry()
    # The metrics middleware wraps every request, shed ones included: the 503 of the limiter
    # are counted with route="/predict", where the SLO queries look for them.
    metrics = instrument(app, registry, model_version=version)
    in_flight = Gauge("trivision_in_flight", "Requests to /predict being handled.",
                      registry=registry)  # fmt: skip
    if limiter is not None:
        in_flight.set_function(lambda: limiter.in_flight)
    drift = DriftMonitor(
        settings.model_dir / "reference.npz",
        Gauge(
            "trivision_input_psi",
            "PSI of the last images against the training images.",
            ["feature"],
            registry=registry,
        ),
    )

    @app.exception_handler(Exception)
    async def server_error(request: Request, error: Exception) -> JSONResponse:
        """An unexpected error: a 500 that still says which version failed (canary check)."""
        log.error("error", extra={"fields": {"model_version": version, "pod": settings.pod,
                                             "error": repr(error)}})  # fmt: skip
        return JSONResponse({"detail": "internal error"}, status_code=500,
                            headers={"X-Model-Version": version})  # fmt: skip

    @app.exception_handler(StarletteHTTPException)
    async def http_error(request: Request, error: StarletteHTTPException) -> Response:
        """The usual answer of an HTTP error (422, 503 of the limiter...), with the version."""
        response = await http_exception_handler(request, error)
        response.headers["X-Model-Version"] = version
        return response

    @app.get("/health/live")
    def live() -> dict:
        return {"status": "alive"}

    @app.get("/health/ready")
    def ready() -> Response:
        if "model" not in state:
            return JSONResponse({"status": "loading"}, status_code=503)
        return JSONResponse({"status": "ready", "model_version": version})

    @app.get("/version")
    def describe() -> dict:
        return manifest

    admission = [Depends(limiter.admission)] if limiter is not None else []

    @app.post("/predict", dependencies=admission)
    async def predict(body: PredictRequest, request: Request, response: Response) -> dict:
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        response.headers["X-Model-Version"] = version
        try:
            raw = base64.b64decode(body.image, validate=True)
        except binascii.Error as error:
            raise HTTPException(422, f"image is not valid base64: {error}") from error
        if len(raw) != np.prod(SHAPE):
            raise HTTPException(422, f"image must have {np.prod(SHAPE)} bytes, got {len(raw)}")
        image = np.frombuffer(raw, dtype=np.uint8).reshape(SHAPE)
        if settings.fault_rate and random.random() < settings.fault_rate:
            raise RuntimeError("injected fault (TRIVISION_FAULT_RATE)")
        started = time.perf_counter()
        if settings.extra_latency_ms:
            await asyncio.sleep(settings.extra_latency_ms / 1000)  # injected slowness
        # In a thread: the event loop keeps receiving requests while the model computes.
        probabilities = (await asyncio.to_thread(state["model"].predict, image[None]))[0]
        label = CLASSES[int(probabilities.argmax())]
        confidence = float(probabilities.max())
        metrics.predictions.labels(label=label).inc()
        metrics.confidence.observe(confidence)
        drift.add(image)
        log.info("prediction", extra={"fields": {
            "request_id": request_id, "model_version": version, "pod": settings.pod,
            "label": label, "confidence": round(confidence, 4),
            "model_ms": round((time.perf_counter() - started) * 1000, 2)}})  # fmt: skip
        response.headers["X-Request-ID"] = request_id
        return {"label": label, "confidence": confidence, "model_version": version}

    app.state.limiter = limiter  # for the tests
    return app


def create_app_from_env() -> FastAPI:
    """The application configured by the environment variables (uvicorn ``--factory``)."""
    return create_app(Settings.from_env())
