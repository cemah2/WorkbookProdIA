"""Talk to Triton Inference Server over HTTP (P12 lab, step B).

    python triton_client.py --url http://localhost:8100 health
    python triton_client.py --url http://localhost:8100 metadata --model trivision
    python triton_client.py --url http://localhost:8100 predict --model trivision --n 64

Triton speaks the "KServe v2" inference protocol: ``GET /v2/health/ready``,
``GET /v2/models/<model>``, ``POST /v2/models/<model>/infer``. A request can carry its
tensors in JSON (lists of numbers: 36 864 of them per image), or, with Triton's
"binary data" extension used here, as raw bytes after a short JSON header:

    body = JSON header + raw bytes of the tensor
    header "Inference-Header-Content-Length" = length of the JSON header, in bytes

The answer has the same form: a JSON header, then the raw float32 bytes of the logits.
We use ``requests`` only (no Triton client package): the protocol stays visible.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import requests

CLASSES = ["cardboard", "glass", "metal", "paper", "plastic", "trash"]
HERE = Path(__file__).resolve().parent


def infer(session: requests.Session, url: str, model: str, images: np.ndarray) -> np.ndarray:
    """Logits (N, 6) float32 of a batch of uint8 images (N, 3, 96, 128), from Triton."""
    raw = np.ascontiguousarray(images, dtype=np.uint8).tobytes()
    header = json.dumps({
        "inputs": [{"name": "images", "shape": list(images.shape), "datatype": "UINT8",
                    "parameters": {"binary_data_size": len(raw)}}],
        "outputs": [{"name": "logits", "parameters": {"binary_data": True}}],
    }).encode()  # fmt: skip
    response = session.post(
        f"{url}/v2/models/{model}/infer",
        data=header + raw,
        headers={"Inference-Header-Content-Length": str(len(header)),
                 "Content-Type": "application/octet-stream"},
        timeout=30,
    )  # fmt: skip
    if response.status_code != 200:
        raise RuntimeError(f"Triton answered {response.status_code}: {response.text[:300]}")
    size = int(response.headers["Inference-Header-Content-Length"])
    meta = json.loads(response.content[:size])
    shape = meta["outputs"][0]["shape"]
    return np.frombuffer(response.content[size:], dtype=np.float32).reshape(shape)


def main() -> None:
    parser = argparse.ArgumentParser(description="A small client for Triton Inference Server")
    parser.add_argument("--url", default="http://localhost:8100")
    parser.add_argument("action", choices=["health", "metadata", "config", "predict"])
    parser.add_argument("--model", default="trivision")
    parser.add_argument("--n", type=int, default=64, help="images to predict (predict)")
    parser.add_argument("--batch", type=int, default=8, help="images per request (predict)")
    args = parser.parse_args()
    session = requests.Session()
    if args.action == "health":
        for path in ("/v2/health/live", "/v2/health/ready", f"/v2/models/{args.model}/ready"):
            print(f"GET {path}: {session.get(args.url + path, timeout=5).status_code}")
        return
    if args.action in ("metadata", "config"):
        suffix = "/config" if args.action == "config" else ""
        answer = session.get(f"{args.url}/v2/models/{args.model}{suffix}", timeout=5)
        print(json.dumps(answer.json(), indent=1))
        return
    val = np.load(HERE / "data" / "val.npz")
    images, labels = val["images"][: args.n], val["labels"][: args.n]
    logits = np.concatenate([
        infer(session, args.url, args.model, images[i : i + args.batch])
        for i in range(0, len(images), args.batch)
    ])  # fmt: skip
    predicted = logits.argmax(1)
    print(f"{len(images)} validation images in requests of {args.batch}: logits {logits.shape} "
          f"{logits.dtype}; accuracy {np.mean(predicted == labels):.3f}")  # fmt: skip
    print("first 5:", [CLASSES[i] for i in predicted[:5]], "true:",
          [CLASSES[i] for i in labels[:5]])  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
