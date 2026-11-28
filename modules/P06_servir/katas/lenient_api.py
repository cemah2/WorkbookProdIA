"""P06 · An API that accepts invalid inputs (P06.11).

This parcel inspection service answers 200 to parcels that make no sense (a weight of 0 g,
a parcel 5 m long, "fragile": "yes"), crashes with a 500 on an unknown production line, and
silently ignores a misspelled field. Fix YOUR copy (mon_travail/P06_servir/katas/lenient_api.py)
so that it follows the contract of create_app, then run:

    python -m pytest modules/P06_servir/tests/test_lenient_api.py -q
"""

from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel

LINES = ("A", "B", "C")


class Parcel(BaseModel):
    weight_g: float
    length_mm: float
    line: str
    fragile: bool = False


def create_app(model: Any) -> FastAPI:
    """Return the parcel inspection service: POST /predict decides "accept" or "reject".

    Contract of the request body (a JSON object), every violation answered by 422:
    - "weight_g": a JSON number (not a string, not a boolean), strictly greater than 0;
    - "length_mm": a JSON number, strictly greater than 0 and at most 2000;
    - "line": one of "A", "B", "C";
    - "fragile": true or false (a JSON boolean: not "yes", not 1), REQUIRED;
    - no other field (a misspelled "fragil" must be refused, not ignored).
    A valid parcel never gives a 500, an invalid one never reaches the model.

    Response (200): {"decision": "reject"} if model.predict(features)[0] == 1, else
    {"decision": "accept"}, with features = [[weight_g, length_mm, index of line in LINES,
    1.0 if fragile else 0.0]].
    """
    app = FastAPI(title="TriVision parcels")

    @app.post("/predict")
    def predict(parcel: Parcel) -> dict[str, str]:
        assert parcel.line in LINES, f"unknown line {parcel.line}"
        features = [
            [parcel.weight_g, parcel.length_mm, LINES.index(parcel.line), float(parcel.fragile)]
        ]
        label = int(model.predict(features)[0])
        return {"decision": "reject" if label == 1 else "accept"}

    return app
