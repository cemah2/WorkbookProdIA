"""The prediction API: is a machine about to fail? (P06)

Run:  MODEL_DIR=model uv run uvicorn maintenance.api:app --port 8000
"""

import json
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

import pandas as pd
import sklearn
import skops.io as sio
import yaml
from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from maintenance.schema import FEATURES, MACHINE_TYPES, RANGES

MAX_BATCH = 1000


def sensor(name: str):
    """A strict JSON number within the bounds of schema.RANGES (the same as for training)."""
    low, high = RANGES[name]
    return Annotated[float, Field(ge=low, le=high, strict=True)]


class MachineReading(BaseModel):
    """One reading of a machine's sensors."""

    model_config = ConfigDict(extra="forbid")

    type: Literal[MACHINE_TYPES]  # Literal["L", "M", "H"], read from schema.py
    air_temperature_k: sensor("air_temperature_k")
    process_temperature_k: sensor("process_temperature_k")
    rotational_speed_rpm: sensor("rotational_speed_rpm")
    torque_nm: sensor("torque_nm")
    tool_wear_min: sensor("tool_wear_min")


class PredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    readings: Annotated[list[MachineReading], Field(min_length=1, max_length=MAX_BATCH)]


class Prediction(BaseModel):
    # The model's score in [0, 1] (predict_proba). It is NOT a calibrated probability (see
    # MODEL_CARD.md): only its comparison with the threshold means something.
    failure_score: float
    maintenance_needed: bool  # failure_score >= threshold


class PredictResponse(BaseModel):
    predictions: list[Prediction]
    threshold: float
    model_version: str


def load_model_dir(model_dir: Path) -> tuple[Any, float, str]:
    """Read an MLflow model folder: (pipeline, decision threshold, version)."""
    mlmodel = yaml.safe_load((model_dir / "MLmodel").read_text())
    flavor = mlmodel["flavors"]["sklearn"]
    if flavor["sklearn_version"] != sklearn.__version__:
        raise RuntimeError(
            f"model trained with scikit-learn {flavor['sklearn_version']}, "
            f"but this environment has {sklearn.__version__}"
        )
    model = sio.load(
        model_dir / flavor["pickled_model"], trusted=flavor.get("skops_trusted_types", [])
    )
    threshold = float(mlmodel["metadata"]["threshold"])
    info = json.loads((model_dir / "version.json").read_text())
    return model, threshold, f"{info['name']}/{info['version']}"


def create_app(model_dir: Path | None = None) -> FastAPI:
    """The application; the model is loaded once, at start-up (P06 §3)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        folder = model_dir or Path(os.environ.get("MODEL_DIR", "model"))
        app.state.model, app.state.threshold, app.state.version = load_model_dir(folder)
        yield

    app = FastAPI(title="TriVision predictive maintenance", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> dict[str, Any]:
        state = request.app.state
        return {"status": "ok", "model_version": state.version, "threshold": state.threshold}

    @app.post("/predict", response_model=PredictResponse)
    def predict(body: PredictRequest, request: Request) -> PredictResponse:
        state = request.app.state
        threshold = state.threshold
        X = pd.DataFrame([r.model_dump() for r in body.readings], columns=FEATURES)
        probabilities = state.model.predict_proba(X)[:, 1]  # one call for the whole batch
        return PredictResponse(
            predictions=[
                Prediction(failure_score=float(p), maintenance_needed=bool(p >= threshold))
                for p in probabilities
            ],
            threshold=threshold,
            model_version=state.version,
        )

    return app


app = create_app()  # what uvicorn serves; nothing is loaded before the server starts
