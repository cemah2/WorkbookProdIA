"""The TriVision API: ONNX Runtime behind FastAPI, observable and ready for Kubernetes.

    uvicorn app:app --host 0.0.0.0 --port 8080        # from api/, with the katas importable

It is the API of P06, grown up for production (P12 §1 to §5):
- ``POST /predict``: one image, ``{"image": base64 of the 36 864 raw bytes (uint8,
  3 x 96 x 128)}`` -> ``{"label", "confidence", "model_version"}``; header
  ``X-Model-Version`` (the canary check of step H counts it);
- ``GET /health/live`` (the process answers) and ``GET /health/ready`` (the model is
  loaded): the two probes of Kubernetes;
- ``GET /metrics``: YOUR kata P12.8 (``instrument``), plus the drift of the inputs
  (``trivision_input_psi{feature}``, YOUR kata P12.7) recomputed every 50 images;
- optional dynamic batching: YOUR kata P12.9 (``DynamicBatcher``), when
  ``TRIVISION_BATCHING=1``;
- one JSON line per prediction on stdout (a structured log: ``docker logs`` or
  ``kubectl logs`` show it, a log collector can index it).

Configuration, by environment variables (same image, other settings: the rule of the
"twelve-factor app", a well-known list of good practices for web services):
    TRIVISION_MODEL_PATH      model/model.onnx
    TRIVISION_MODEL_VERSION   v1
    TRIVISION_REFERENCE       model/reference.npz (training features, from prepare.py)
    TRIVISION_THREADS         2        (threads of ONNX Runtime)
    TRIVISION_BATCHING        0        (1: group concurrent requests)
    TRIVISION_MAX_BATCH       8
    TRIVISION_MAX_DELAY_MS    2
    TRIVISION_FAULT_RATE      0        (share of requests that fail on purpose: fault
                                        injection, to test alerts and the canary check)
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
from pathlib import Path

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from features import FEATURES, image_features
from prometheus_client import CollectorRegistry, Gauge
from pydantic import BaseModel

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent.parent / "katas"))  # mon_travail/P12_.../katas, on dev
sys.path.insert(0, str(HERE / "katas"))  # /app/katas, in the image
from batching import DynamicBatcher  # noqa: E402  (YOUR kata P12.9)
from drift import psi  # noqa: E402  (YOUR kata P12.7)
from metrics import instrument  # noqa: E402  (YOUR kata P12.8)

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
SHAPE = (3, 96, 128)
WINDOW, EVERY = 200, 50  # drift: the last 200 images, recomputed every 50


def setting(name: str, default: str) -> str:
    return os.environ.get(f"TRIVISION_{name}", default)


MODEL_PATH = Path(setting("MODEL_PATH", str(HERE / "model" / "model.onnx")))
MODEL_VERSION = setting("MODEL_VERSION", "v1")
REFERENCE_PATH = Path(setting("REFERENCE", str(HERE / "model" / "reference.npz")))
THREADS = int(setting("THREADS", "2"))
BATCHING = setting("BATCHING", "0") == "1"
MAX_BATCH = int(setting("MAX_BATCH", "8"))
MAX_DELAY_S = float(setting("MAX_DELAY_MS", "2")) / 1000
FAULT_RATE = float(setting("FAULT_RATE", "0"))


class JsonFormatter(logging.Formatter):
    """One JSON object per line: the fields of ``extra={"fields": {...}}`` and the basics."""

    def format(self, record: logging.LogRecord) -> str:
        line = {"ts": round(record.created, 3), "level": record.levelname,
                "event": record.getMessage()}  # fmt: skip
        line.update(getattr(record, "fields", {}))
        return json.dumps(line)


log = logging.getLogger("trivision")
handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JsonFormatter())
log.addHandler(handler)
log.setLevel(logging.INFO)
log.propagate = False


class Model:
    """The ONNX Runtime session, and a ``predict`` on a batch of images."""

    def __init__(self, path: Path) -> None:
        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        self.session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0].name

    def predict(self, images: list[np.ndarray]) -> list[np.ndarray]:
        logits = self.session.run(None, {self.input: np.stack(images)})[0]
        exp = np.exp(logits - logits.max(axis=1, keepdims=True))
        return list(exp / exp.sum(axis=1, keepdims=True))  # one probability vector per image


class DriftMonitor:
    """The features of the last ``WINDOW`` images, compared with the training reference."""

    def __init__(self, reference_path: Path, gauge: Gauge) -> None:
        data = np.load(reference_path)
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


state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    started = time.perf_counter()
    state["model"] = Model(MODEL_PATH)
    if BATCHING:
        batcher = DynamicBatcher(state["model"].predict, max_batch_size=MAX_BATCH,
                                 max_delay_s=MAX_DELAY_S)  # fmt: skip
        state["batcher"] = batcher
        batch_calls.set_function(lambda: batcher.batches)  # read at each scrape
        batch_items.set_function(lambda: batcher.items)
    log.info("model loaded", extra={"fields": {
        "model_version": MODEL_VERSION, "path": str(MODEL_PATH), "batching": BATCHING,
        "seconds": round(time.perf_counter() - started, 2)}})  # fmt: skip
    yield
    if "batcher" in state:
        await state["batcher"].close()
    state.clear()


app = FastAPI(title="TriVision API", lifespan=lifespan)
registry = CollectorRegistry()
metrics = instrument(app, registry, model_version=MODEL_VERSION)
batch_calls = Gauge("trivision_batcher_batches", "Calls of the model by the dynamic batcher "
                    "(0 when batching is off).", registry=registry)  # fmt: skip
batch_items = Gauge("trivision_batcher_items", "Images computed in those calls.",
                    registry=registry)  # fmt: skip
drift = DriftMonitor(
    REFERENCE_PATH,
    Gauge(
        "trivision_input_psi",
        "PSI of the last images against the training images.",
        ["feature"],
        registry=registry,
    ),  # fmt: skip
)


@app.exception_handler(Exception)
async def server_error(request: Request, error: Exception) -> JSONResponse:
    """An unexpected error: a 500 that still says which version failed (canary check)."""
    log.error("error", extra={"fields": {"model_version": MODEL_VERSION, "error": repr(error)}})
    return JSONResponse({"detail": "internal error"}, status_code=500,
                        headers={"X-Model-Version": MODEL_VERSION})  # fmt: skip


class PredictRequest(BaseModel):
    image: str  # base64 of the raw uint8 pixels, channels first (3, 96, 128)


@app.get("/health/live")
def live() -> dict:
    return {"status": "alive"}


@app.get("/health/ready")
def ready() -> Response:
    if "model" not in state:
        return JSONResponse({"status": "loading"}, status_code=503)
    return JSONResponse({"status": "ready", "model_version": MODEL_VERSION})


@app.post("/predict")
async def predict(body: PredictRequest, request: Request, response: Response) -> dict:
    request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
    try:
        raw = base64.b64decode(body.image, validate=True)
    except binascii.Error as error:
        raise HTTPException(422, f"image is not valid base64: {error}") from error
    if len(raw) != np.prod(SHAPE):
        raise HTTPException(422, f"image must have {np.prod(SHAPE)} bytes, got {len(raw)}")
    image = np.frombuffer(raw, dtype=np.uint8).reshape(SHAPE)
    if FAULT_RATE and random.random() < FAULT_RATE:
        raise RuntimeError("injected fault (TRIVISION_FAULT_RATE)")
    started = time.perf_counter()
    if "batcher" in state:
        probabilities = await state["batcher"].submit(image)
    else:  # in a thread: the event loop keeps receiving requests while the model computes
        probabilities = (await asyncio.to_thread(state["model"].predict, [image]))[0]
    label = CLASSES[int(probabilities.argmax())]
    confidence = float(probabilities.max())
    metrics.predictions.labels(label=label).inc()
    metrics.confidence.observe(confidence)
    drift.add(image)
    log.info("prediction", extra={"fields": {
        "request_id": request_id, "model_version": MODEL_VERSION, "label": label,
        "confidence": round(confidence, 4),
        "model_ms": round((time.perf_counter() - started) * 1000, 2)}})  # fmt: skip
    response.headers["X-Model-Version"] = MODEL_VERSION
    response.headers["X-Request-ID"] = request_id
    return {"label": label, "confidence": confidence, "model_version": MODEL_VERSION}
