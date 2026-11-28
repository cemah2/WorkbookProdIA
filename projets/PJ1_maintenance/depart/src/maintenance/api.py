"""The prediction API: is a machine about to fail? (P06)

Run:  MODEL_DIR=model uv run uvicorn maintenance.api:app --port 8000
"""

import json
from pathlib import Path
from typing import Any

import sklearn
import skops.io as sio
import yaml
from fastapi import FastAPI

MAX_BATCH = 1000

# TODO (J3): the pydantic models of the requests and responses (P06 §3).
# - MachineReading: type (one of schema.MACHINE_TYPES: Literal[MACHINE_TYPES] reads them from
#   schema.py instead of copying them) and the five sensors of schema.RANGES, each a
#   STRICT number (a string such as "42.8" is refused) within ITS bounds of schema.RANGES:
#   read the bounds from schema.py, never copy them. Unknown fields are refused.
# - PredictRequest: readings, a list of 1 to MAX_BATCH MachineReading; nothing else.
# - Prediction: failure_score (float, the model's predict_proba for class 1) and
#   maintenance_needed (bool: failure_score >= threshold).
# - PredictResponse: predictions (one per reading, same order), threshold, model_version.


def load_model_dir(model_dir: Path) -> tuple[Any, float, str]:
    """Provided: read an MLflow model folder and return (pipeline, threshold, version).

    The folder is the one written by maintenance.export (or train --local): MLmodel,
    model.skops, version.json. Refuses a model saved with another scikit-learn version.
    """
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
    """The application. The model is loaded ONCE, at start-up, in a lifespan (P06 §3).

    - model_dir: the model folder; when None, the environment variable MODEL_DIR (default
      "model"), read when the server STARTS, not when this function is called.
    - GET /health -> {"status": "ok", "model_version": ..., "threshold": ...}.
    - POST /predict, body PredictRequest -> PredictResponse; ONE predict_proba call for the
      whole batch, on a DataFrame whose columns are schema.FEATURES. An invalid body gets the
      422 that FastAPI produces from the pydantic models.
    """
    raise NotImplementedError("PJ1 J3: create_app")


# TODO (J3): once create_app works, uncomment this line: it is the object uvicorn serves
# ("maintenance.api:app"); nothing is loaded before the server starts.
# app = create_app()
