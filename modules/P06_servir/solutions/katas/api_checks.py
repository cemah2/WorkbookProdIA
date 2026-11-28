"""P06 · Tests of an API, written as checks that catch the bugs (P06.8, reference)."""

from fastapi.testclient import TestClient

VERSION = "test-1"


def image(total: float) -> list[float]:
    """An image of 64 pixels whose sum is total (the fake model predicts round(total) % 10)."""
    pixels = [0.0] * 64
    remaining = total
    for i in range(64):  # fill pixel by pixel, at most 16 each
        pixels[i] = min(16.0, remaining)
        remaining -= pixels[i]
        if remaining <= 0:
            break
    return pixels


def check_api(client: TestClient) -> None:
    """Call the API through client and assert that it follows the contract (see the stub)."""
    # 1. Liveness, and which model is served.
    health = client.get("/health")
    assert health.status_code == 200, f"/health: expected 200, got {health.status_code}"
    assert health.json() == {"status": "ok", "model_version": VERSION}, health.json()

    # 2. A valid batch: one prediction per image, in order (sums 0, 3, 17 and 40).
    response = client.post("/predict", json={"images": [image(t) for t in (0, 3, 17, 40)]})
    assert response.status_code == 200, f"valid batch: expected 200, got {response.status_code}"
    body = response.json()
    assert body["predictions"] == [0, 3, 7, 0], body
    assert body["model_version"] == VERSION, body

    # 3. The limits are inclusive: pixels 0 and 16, a batch of exactly 100 images.
    edge = [16.0] + [0.0] * 63
    assert client.post("/predict", json={"images": [edge]}).json()["predictions"] == [6]
    big = client.post("/predict", json={"images": [image(1)] * 100})
    assert big.status_code == 200 and big.json()["predictions"] == [1] * 100

    # 4. Every invalid body is refused with 422, never 200 nor 500.
    valid = image(3)
    invalid_bodies = {
        "63 pixels": {"images": [valid[:-1]]},
        "65 pixels": {"images": [[*valid, 0.0]]},
        "pixel 17": {"images": [[17.0] + valid[1:]]},
        "pixel -1": {"images": [[-1.0] + valid[1:]]},
        "pixel as a string": {"images": [["3"] + valid[1:]]},
        "pixel as a boolean": {"images": [[True] + valid[1:]]},
        "empty batch": {"images": []},
        "101 images": {"images": [valid] * 101},
        "unknown field": {"images": [valid], "threshold": 0.5},
        "missing field": {},
    }
    for name, payload in invalid_bodies.items():
        status = client.post("/predict", json=payload).status_code
        assert status == 422, f"{name}: expected 422, got {status}"
