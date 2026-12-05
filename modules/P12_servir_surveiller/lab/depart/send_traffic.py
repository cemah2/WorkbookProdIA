"""Send a steady stream of camera images to the API, normal or darker (P12 lab, step E).

    python send_traffic.py --url http://localhost:8020 --rate 20 --minutes 5
    python send_traffic.py --url http://localhost:8020 --rate 20 --minutes 4 --darken 0.75

It stands for the production line: ``--rate`` images per second, picked at random among
the validation images. ``--darken 0.75`` multiplies every pixel by 0.75: a lamp of the line
has failed, the camera sees darker objects than the training images (a DATA drift: the
objects did not change, the inputs did). First a line with the mean brightness sent, then
every 30 s a line: images sent, errors, and the labels most often answered.
"""

import argparse
import base64
import collections
import time
from pathlib import Path

import numpy as np
import requests

HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description="Steady traffic of images for the API")
    parser.add_argument("--url", default="http://localhost:8020")
    parser.add_argument("--rate", type=float, default=20.0, help="images per second")
    parser.add_argument("--minutes", type=float, default=5.0)
    parser.add_argument("--darken", type=float, default=1.0, help="pixel factor, 1 = unchanged")
    args = parser.parse_args()
    images = np.load(HERE / "data" / "val.npz")["images"]
    if args.darken != 1.0:
        images = np.clip(images.astype(np.float32) * args.darken, 0, 255).astype(np.uint8)
    bodies = [{"image": base64.b64encode(img.tobytes()).decode()} for img in images]
    session, rng = requests.Session(), np.random.default_rng(0)
    sent, errors, labels = 0, 0, collections.Counter()
    started = next_report = time.perf_counter()
    stop = started + args.minutes * 60
    print(f"{args.rate:.0f} images/s for {args.minutes:g} min, darken {args.darken}, "
          f"mean brightness {images.mean() / 255:.3f}", flush=True)  # fmt: skip
    while (now := time.perf_counter()) < stop:
        i = int(rng.integers(len(bodies)))
        try:
            answer = session.post(f"{args.url}/predict", json=bodies[i], timeout=10)
            if answer.status_code == 200:
                labels[answer.json()["label"]] += 1
            else:
                errors += 1
        except requests.RequestException:
            errors += 1
        sent += 1
        if now >= next_report:
            top = ", ".join(f"{k} {v}" for k, v in labels.most_common(3))
            print(f"{now - started:5.0f} s: {sent} sent, {errors} errors | {top}", flush=True)
            next_report += 30
        time.sleep(max(0.0, started + sent / args.rate - time.perf_counter()))  # keep the pace


if __name__ == "__main__":
    main()
