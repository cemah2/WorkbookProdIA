"""A closed-loop load test: N clients, each sends one image, waits, sends the next (step C).

    python load_test.py triton --model trivision --concurrency 1,4,16 --duration 10
    python load_test.py api --url http://localhost:8080 --concurrency 1,4,16

For each level of concurrency (the number of clients working at the same time), each
client thread sends requests of ONE image, one after the other, during ``--duration``
seconds, on its own HTTP connection kept open. The script prints, per level: the requests
answered, the errors, the throughput (requests per second), the latency p50 and p99.
It also reads the metrics page of the server before and after each level, and prints
the average batch actually computed: (images computed) / (calls of the model).

The clients run on the same machine as the server and share its cores: on a small
machine they take part of the CPU, which caps what you can measure. Note it.
"""

import argparse
import base64
import re
import threading
import time
from pathlib import Path

import numpy as np
import requests
from triton_client import infer

HERE = Path(__file__).resolve().parent


def batch_counters(args: argparse.Namespace) -> tuple[float, float]:
    """(images computed, executions of the model) so far, read on the metrics page.

    Triton: ``nv_inference_count`` and ``nv_inference_exec_count`` of the model (port
    8102 on dev), summed over versions; the API: ``trivision_batcher_items`` and
    ``trivision_batcher_batches`` (its ``/metrics``, both 0 when batching is off)."""
    if args.target == "triton":
        text = requests.get(args.metrics_url, timeout=5).text
        names, labels = (
            ("nv_inference_count", "nv_inference_exec_count"),
            (rf'{{model="{args.model}",version="[^"]*"}}'),
        )
    else:
        text = requests.get(f"{args.url}/metrics", timeout=5).text
        names, labels = ("trivision_batcher_items", "trivision_batcher_batches"), ""
    values = [sum(float(v) for v in re.findall(rf"^{name}{labels} (\S+)$", text, flags=re.M))
              for name in names]  # fmt: skip
    return values[0], values[1]


def make_sender(args: argparse.Namespace, images: np.ndarray):
    """A function (session, index) -> None that sends one image and checks the answer."""
    if args.target == "triton":

        def send(session: requests.Session, i: int) -> None:
            logits = infer(session, args.url, args.model, images[i : i + 1])
            assert logits.shape == (1, 6)

        return send
    bodies = [{"image": base64.b64encode(img.tobytes()).decode()} for img in images]

    def send(session: requests.Session, i: int) -> None:
        response = session.post(f"{args.url}/predict", json=bodies[i], timeout=30)
        response.raise_for_status()

    return send


def run_level(send, n_images: int, concurrency: int, duration: float) -> dict[str, float]:
    """Run ``concurrency`` client threads for ``duration`` seconds; collect latencies."""
    latencies: list[float] = []
    errors = [0]
    lock = threading.Lock()
    stop = time.perf_counter() + duration

    def client(seed: int) -> None:
        session = requests.Session()
        rng = np.random.default_rng(seed)
        own, failed = [], 0
        while time.perf_counter() < stop:
            started = time.perf_counter()
            try:
                send(session, int(rng.integers(n_images)))
                own.append(time.perf_counter() - started)
            except Exception:  # noqa: BLE001 (a failed request is a measure, not a crash)
                failed += 1
        with lock:
            latencies.extend(own)
            errors[0] += failed

    threads = [threading.Thread(target=client, args=(s,)) for s in range(concurrency)]
    started = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    elapsed = time.perf_counter() - started
    ms = np.asarray(latencies) * 1000
    return {
        "requests": len(ms),
        "errors": errors[0],
        "rps": len(ms) / elapsed,
        "p50": float(np.percentile(ms, 50)) if len(ms) else float("nan"),
        "p99": float(np.percentile(ms, 99)) if len(ms) else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Closed-loop load test of Triton or the API")
    parser.add_argument("target", choices=["triton", "api"])
    parser.add_argument("--url", default=None, help="default: :8100 (triton), :8080 (api)")
    parser.add_argument("--model", default="trivision", help="Triton model name")
    parser.add_argument("--metrics-url", default="http://localhost:8102/metrics")
    parser.add_argument("--concurrency", default="1,4,16")
    parser.add_argument("--duration", type=float, default=10.0, help="seconds per level")
    args = parser.parse_args()
    args.url = args.url or ("http://localhost:8100" if args.target == "triton"
                            else "http://localhost:8080")  # fmt: skip
    images = np.load(HERE / "data" / "val.npz")["images"]
    send = make_sender(args, images)
    send(requests.Session(), 0)  # warm-up: the first request pays one-time costs
    name = args.model if args.target == "triton" else args.url
    print(f"{args.target} {name}: {args.duration:.0f} s per level, one image per request")
    print("clients | requests | errors | req/s | p50 ms | p99 ms | images per model call")
    for concurrency in [int(c) for c in args.concurrency.split(",")]:
        before = batch_counters(args)
        row = run_level(send, len(images), concurrency, args.duration)
        after = batch_counters(args)
        calls = after[1] - before[1]
        per_call = f"{(after[0] - before[0]) / calls:.2f}" if calls else "- (no batcher)"
        print(f"{concurrency:7d} | {row['requests']:8d} | {row['errors']:6d} | "
              f"{row['rps']:5.0f} | {row['p50']:6.1f} | {row['p99']:6.1f} | {per_call}",
              flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
