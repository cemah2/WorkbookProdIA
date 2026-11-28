"""P06 · The /predict endpoint and its schema (P06.7).

Write the two pydantic schemas and the body of the endpoint in YOUR copy
(mon_travail/P06_servir/katas/predict_api.py), then run:

    python -m pytest modules/P06_servir/tests/test_predict_api.py -q

The lab (step B) mounts this router on the application of P06.10, whose state holds the
model loaded at startup: request.app.state.model and request.app.state.model_version.
"""

import numpy as np  # noqa: F401 (you will need it)
from fastapi import APIRouter, Request
from pydantic import BaseModel

N_PIXELS = 64  # an 8 x 8 image, flattened
MAX_BATCH = 100  # images per request


class PredictRequest(BaseModel):
    """The body of POST /predict: a batch of images.

    One field, "images": a list of 1 to MAX_BATCH images; each image is a list of exactly
    N_PIXELS pixels; each pixel is a JSON number (an int or a float: a string such as "3"
    or a boolean such as true is refused) from 0 to 16, both included. Any other field is
    refused. Every rule is declared in the schema (pydantic Field constraints and model
    configuration), so that FastAPI answers 422 to an invalid body without calling the
    endpoint, and documents the rules in /openapi.json.
    """

    # TODO P06.7: the field `images`, with its constraints, and the model configuration


class PredictResponse(BaseModel):
    """The body of the answer: "predictions" (list of int, one per image, in the order of
    the request) and "model_version" (str, the version of the model that predicted)."""

    # TODO P06.7: the two fields


router = APIRouter()


@router.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request) -> PredictResponse:
    """Predict the digit of each image of the batch.

    - X = the images as a NumPy array of floats, shape (n_images, N_PIXELS);
    - ONE call to request.app.state.model.predict(X) for the whole batch (never one call per
      image: P06 §6);
    - the predictions are returned as Python ints (int(label)), with
      model_version = request.app.state.model_version.

    Example: with a model that predicts the sum of the pixels modulo 10, the body
    {"images": [[0.0] * 64, [3.0] + [0.0] * 63]} gives
    {"predictions": [0, 3], "model_version": "..."}.

    Keep it a plain `def`: FastAPI runs it in a thread pool (P06 §5).
    """
    raise NotImplementedError("P06.7")
