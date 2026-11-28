"""P06 · The /predict endpoint and its schema (P06.7, reference)."""

from typing import Annotated

import numpy as np
from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field

N_PIXELS = 64  # an 8 x 8 image, flattened
MAX_BATCH = 100  # images per request

# One pixel: a JSON number (int or float) from 0 to 16. strict=True refuses "3" and true,
# which pydantic would otherwise convert silently (lax mode).
Pixel = Annotated[float, Field(ge=0, le=16, strict=True)]
# One image: exactly 64 pixels.
Image = Annotated[list[Pixel], Field(min_length=N_PIXELS, max_length=N_PIXELS)]


class PredictRequest(BaseModel):
    """A batch of 1 to MAX_BATCH images of N_PIXELS grey levels (0 to 16)."""

    model_config = ConfigDict(extra="forbid")  # an unknown field is an error, not ignored

    images: Annotated[list[Image], Field(min_length=1, max_length=MAX_BATCH)]


class PredictResponse(BaseModel):
    """One predicted digit per image, in the same order, and the version of the model."""

    predictions: list[int]
    model_version: str


router = APIRouter()


@router.post("/predict", response_model=PredictResponse)
def predict(body: PredictRequest, request: Request) -> PredictResponse:
    """Predict the digit of each image with the model loaded at startup (app.state).

    A plain `def`: FastAPI runs it in a thread pool, so the CPU work of the model does
    not block the event loop that serves the other requests.
    """
    state = request.app.state
    X = np.asarray(body.images, dtype=np.float64)  # shape (n_images, 64)
    labels = state.model.predict(X)  # ONE call for the whole batch
    return PredictResponse(
        predictions=[int(label) for label in labels],  # NumPy integers -> Python int
        model_version=state.model_version,
    )
