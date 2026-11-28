"""P06 · Tests of an API, written as checks that catch the bugs (P06.8).

This time you do not write the API: you write its TESTS. Complete check_api in YOUR copy
(mon_travail/P06_servir/katas/api_checks.py), then run:

    python -m pytest modules/P06_servir/tests/test_api_checks.py -q

The tests call your check_api on a correct API (it must raise nothing) and on nine buggy
versions (it must raise on each of them). A ❌ describes the bug your checks let through.
"""

from fastapi.testclient import TestClient

VERSION = "test-1"


def image(total: float) -> list[float]:
    """Provided: an image of 64 pixels (each from 0 to 16) whose pixels add up to total.

    >>> image(17)[:3]
    [16.0, 1.0, 0.0]
    """
    pixels = [0.0] * 64
    remaining = total
    for i in range(64):  # fill pixel by pixel, at most 16 each
        pixels[i] = min(16.0, remaining)
        remaining -= pixels[i]
        if remaining <= 0:
            break
    return pixels


def check_api(client: TestClient) -> None:
    """Call the API through client and `assert` that it follows this contract.

    The contract of the API (the one of P06.7 and P06.10, served by a FAKE model):
    - GET /health answers 200 and exactly {"status": "ok", "model_version": "test-1"};
    - POST /predict with {"images": [...]}, a list of 1 to 100 images of exactly 64 pixels,
      each pixel a JSON number from 0 to 16 (both included), answers 200 and
      {"predictions": [...], "model_version": "test-1"}, with one prediction per image, in
      order; the fake model predicts, for each image, the sum of its pixels rounded to
      the nearest integer, modulo 10 (image(17) gives 7; use whole sums: NumPy rounds a
      half to the even neighbour, 2.5 gives 2);
    - any other body is refused with 422: a wrong number of pixels, a pixel outside
      [0, 16], a pixel written as a string ("3") or a boolean (true), an empty batch,
      more than 100 images, an unknown field, a missing field.

    The client was created with TestClient(app, raise_server_exceptions=False): a crash of
    the server is a response with the status 500. Each check is an `assert` (with a
    message); check_api returns None when everything is right.

    Example of one check:
        response = client.post("/predict", json={"images": [image(3)]})
        assert response.status_code == 200, f"expected 200, got {response.status_code}"
    """
    raise NotImplementedError("P06.8")
