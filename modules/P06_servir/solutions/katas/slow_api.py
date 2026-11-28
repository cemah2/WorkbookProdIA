"""P06 · An API that reloaded its model at every request, fixed (P06.12, reference)."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import skops.io as sio
from fastapi import FastAPI, Request
from pydantic import BaseModel

TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]  # the trees of a random forest (P05 §5)


def load_model(path: Path) -> Any:
    """Provided: read a scikit-learn model saved with skops (keep this function, and call it)."""
    return sio.load(path, trusted=TRUSTED_TYPES)


class Images(BaseModel):
    images: list[list[float]]


def create_app(model_path: Path) -> FastAPI:
    """The digits service, with the model read once at startup (see the stub)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.model = load_model(model_path)  # once per process, before any request
        yield

    app = FastAPI(title="TriVision digits", lifespan=lifespan)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/predict")
    def predict(body: Images, request: Request) -> dict[str, list[int]]:  # def: thread pool
        labels = request.app.state.model.predict(np.asarray(body.images, dtype=np.float64))
        return {"predictions": [int(label) for label in labels]}

    return app
