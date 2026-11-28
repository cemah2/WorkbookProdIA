"""P06 · An API that accepted invalid inputs, fixed (P06.11, reference)."""

from typing import Annotated, Any, Literal

from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

LINES = ("A", "B", "C")


class Parcel(BaseModel):
    """A parcel measured on the conveyor. Every rule of the contract is in the schema."""

    model_config = ConfigDict(extra="forbid")  # a misspelled field ("fragil") is an error

    weight_g: Annotated[float, Field(gt=0, strict=True)]  # > 0, a JSON number
    length_mm: Annotated[float, Field(gt=0, le=2000, strict=True)]
    line: Literal["A", "B", "C"]  # replaces the assert: a wrong value is a 422, not a 500
    fragile: Annotated[bool, Field(strict=True)]  # required, true or false only


class Decision(BaseModel):
    decision: Literal["accept", "reject"]


def create_app(model: Any) -> FastAPI:
    """The parcel inspection service (see the stub for the contract)."""
    app = FastAPI(title="TriVision parcels")

    @app.post("/predict", response_model=Decision)
    def predict(parcel: Parcel) -> Decision:
        features = [
            [parcel.weight_g, parcel.length_mm, LINES.index(parcel.line), float(parcel.fragile)]
        ]
        label = int(model.predict(features)[0])
        return Decision(decision="reject" if label == 1 else "accept")

    return app
