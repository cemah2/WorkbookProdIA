"""P06 lab, step C: measure the latency of the API, one request after the other.

Usage (the API running, samples.json written by samples.py):
    python bench_latency.py                         # 300 requests of 1 image
    python bench_latency.py --batch 100 --requests 30
    python bench_latency.py --url http://127.0.0.1:8001   # through the tunnel of step F
"""

import argparse
import json
import sys
import time
from pathlib import Path

import httpx2

KATAS = Path(__file__).resolve().parent.parent / "katas"
sys.path.insert(0, str(KATAS))
from latency import summarize  # noqa: E402 (your kata P06.9)


def main(url: str, n_requests: int, batch: int) -> None:
    images = json.loads(Path("samples.json").read_text())["images"]
    latencies = []
    with httpx2.Client(base_url=url, timeout=30) as client:
        client.post("/predict", json={"images": images[:batch]})  # warm-up, not measured
        start = time.perf_counter()
        for i in range(n_requests):
            first = (i * batch) % (len(images) - batch + 1)
            t0 = time.perf_counter()
            response = client.post("/predict", json={"images": images[first : first + batch]})
            latencies.append(time.perf_counter() - t0)
            response.raise_for_status()  # stop at the first error status (4xx, 5xx)
        duration = time.perf_counter() - start
    s = summarize(latencies, duration)
    print(f"{n_requests} requests of {batch} image(s), one after the other, in {duration:.1f} s")
    print(
        f"p50 {s['p50_ms']:.1f} ms  p95 {s['p95_ms']:.1f} ms  p99 {s['p99_ms']:.1f} ms  "
        f"max {s['max_ms']:.1f} ms  mean {s['mean_ms']:.1f} ms"
    )
    print(
        f"throughput {s['throughput_rps']:.1f} requests/s = "
        f"{s['throughput_rps'] * batch:.0f} images/s"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Sequential latency benchmark of /predict.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=300)
    parser.add_argument("--batch", type=int, default=1, help="images per request")
    args = parser.parse_args()
    main(args.url, args.requests, args.batch)
