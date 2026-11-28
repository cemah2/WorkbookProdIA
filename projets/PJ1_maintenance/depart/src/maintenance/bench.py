"""Latency of the API, one request after the other (P06 §5).

Usage:  uv run python -m maintenance.bench --url http://127.0.0.1:8000 --requests 300
"""

import argparse
import time

import httpx2
import numpy as np

READING = {
    "type": "M",
    "air_temperature_k": 298.1,
    "process_temperature_k": 308.6,
    "rotational_speed_rpm": 1551,
    "torque_nm": 42.8,
    "tool_wear_min": 0,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Sequential latency benchmark of /predict.")
    parser.add_argument("--url", default="http://127.0.0.1:8000")
    parser.add_argument("--requests", type=int, default=300)
    args = parser.parse_args()
    latencies = []
    with httpx2.Client(base_url=args.url, timeout=30) as client:
        client.post("/predict", json={"readings": [READING]})  # warm-up
        for _ in range(args.requests):
            start = time.perf_counter()
            client.post("/predict", json={"readings": [READING]}).raise_for_status()
            latencies.append(1000 * (time.perf_counter() - start))
    p50, p95, p99 = np.percentile(latencies, [50, 95, 99])
    print(f"{args.requests} requests: p50 {p50:.1f} ms  p95 {p95:.1f} ms  p99 {p99:.1f} ms")


if __name__ == "__main__":
    main()
