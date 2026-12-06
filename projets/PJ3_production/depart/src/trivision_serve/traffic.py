"""A steady stream of camera images for the API: the sorting line at work (J5 to J7).

    uv run python -m trivision_serve.traffic --url http://192.168.1.52:30080 --rate 20 --minutes 30
    uv run python -m trivision_serve.traffic --url ... --rate 20 --minutes 20 --darken 0.6

``--rate`` images per second, drawn at random among the validation images (``data/val.npz``),
one request each, as the camera of the line would send them. ``--darken 0.6`` multiplies
every pixel by 0.6: a lamp of the line has failed (a drift of the inputs, P12 §3). Leave it
running during the deployments and the game day: the dashboards and the SLOs need traffic.
Every 30 s, a line: images sent, errors, the most frequent answers, the versions that answered.
Each request opens its own connection: the Service of Kubernetes chooses a pod per CONNECTION,
so one connection kept open would send all the images to the same pod.
"""

import argparse
import base64
import collections
import json
import time
from pathlib import Path

import numpy as np


def bodies(data: Path, darken: float = 1.0) -> list[bytes]:
    """The JSON bodies of POST /predict for the validation images, encoded once."""
    with np.load(data / "val.npz") as files:
        images = files["images"]
    if darken != 1.0:
        images = np.clip(images.astype(np.float32) * darken, 0, 255).astype(np.uint8)
    return [json.dumps({"image": base64.b64encode(img.tobytes()).decode()}).encode()
            for img in images]  # fmt: skip


def main() -> None:
    import httpx2

    parser = argparse.ArgumentParser(description="Steady traffic of images for the API")
    parser.add_argument("--url", required=True, help="the API, e.g. http://<node>:30080")
    parser.add_argument("--rate", type=float, default=20.0, help="images per second")
    parser.add_argument("--minutes", type=float, default=10.0)
    parser.add_argument("--darken", type=float, default=1.0, help="pixel factor, 1 = unchanged")
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    payloads = bodies(args.data, args.darken)
    rng = np.random.default_rng(0)
    sent, errors = 0, 0
    labels, versions = collections.Counter(), collections.Counter()
    print(f"{args.rate:g} images/s for {args.minutes:g} min to {args.url}, darken {args.darken}",
          flush=True)  # fmt: skip
    headers = {"Content-Type": "application/json"}
    no_keepalive = httpx2.Limits(max_keepalive_connections=0)  # a new connection per request
    with httpx2.Client(timeout=10, limits=no_keepalive) as client:
        started = next_report = time.perf_counter()
        stop = started + args.minutes * 60
        while (now := time.perf_counter()) < stop:
            body = payloads[int(rng.integers(len(payloads)))]
            try:
                answer = client.post(f"{args.url}/predict", content=body, headers=headers)
                versions[answer.headers.get("X-Model-Version", "?")] += 1
                if answer.status_code == 200:
                    labels[answer.json()["label"]] += 1
                else:
                    errors += 1
            except httpx2.HTTPError:
                errors += 1
            sent += 1
            if now >= next_report:
                top = ", ".join(f"{k} {v}" for k, v in labels.most_common(3))
                seen = ", ".join(f"{k} {v}" for k, v in sorted(versions.items()))
                print(f"{now - started:5.0f} s: {sent} sent, {errors} errors | {top} | {seen}",
                      flush=True)  # fmt: skip
                next_report += 30
            time.sleep(max(0.0, started + sent / args.rate - time.perf_counter()))


if __name__ == "__main__":
    main()
