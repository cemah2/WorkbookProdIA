"""P06 · An API that reloads its model at every request (P06.12).

It answers correctly, but slowly: with the forest of the lab, every request reads the
17 MB model file again (about 0.2 s) before predicting (about 11 ms), and the event loop
of the server is blocked during all that time. Fix YOUR copy
(mon_travail/P06_servir/katas/slow_api.py) so that it follows the contract of create_app,
then run:

    python -m pytest modules/P06_servir/tests/test_slow_api.py -q
"""

from pathlib import Path
from typing import Any

import numpy as np
import skops.io as sio
from fastapi import FastAPI
from pydantic import BaseModel

TRUSTED_TYPES = ["sklearn.tree._tree.Tree"]  # the trees of a random forest (P05 §5)


def load_model(path: Path) -> Any:
    """Provided: read a scikit-learn model saved with skops (keep this function, and call it)."""
    return sio.load(path, trusted=TRUSTED_TYPES)


class Images(BaseModel):
    images: list[list[float]]


def create_app(model_path: Path) -> FastAPI:
    """Return the digits service: GET /health and POST /predict.

    Contract:
    - the model file is read ONCE per process, with load_model(model_path), BEFORE the
      first request is served (when the server starts); the requests only use the model
      kept in memory;
    - POST /predict {"images": [[64 numbers], ...]} returns
      {"predictions": [model.predict(images) as Python ints]};
    - the endpoint that runs the model is a plain function (`def`, not `async def`): its
      CPU work must not block the event loop that serves the other requests (P06 §5);
    - GET /health returns {"status": "ok"}.
    """
    app = FastAPI(title="TriVision digits (slow)")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/predict")
    async def predict(body: Images) -> dict[str, list[int]]:
        model = load_model(model_path)
        labels = model.predict(np.asarray(body.images, dtype=np.float64))
        return {"predictions": [int(label) for label in labels]}

    return app
