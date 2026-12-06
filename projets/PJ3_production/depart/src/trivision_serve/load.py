"""An OPEN-loop load test: requests arrive at a fixed rate, whether the API keeps up or not (J3).

    uv run python -m trivision_serve.load --url http://localhost:8080 --rate 100 --seconds 20

The camera of the line does not wait for the previous answer before sending the next image:
the arrival rate is set by the line, not by the server. This test reproduces it: request
``i`` leaves at ``i / rate`` seconds, whatever happened to the previous ones (the "closed"
loop of P12, where each client waits for its answer, slows down with the server and hides
the queue). Above the capacity of the API, a queue builds up, and without shedding, every
answer is later than the one before.

It prints the answers by status, the latency of the successful ones (p50, p99), the latency
of all answers by slices of the test (does it grow?), and the throughput actually served.
Run it from another machine than the API's when you can: the client takes CPU too.
"""

import argparse
import asyncio
import time
from pathlib import Path

import numpy as np

from trivision_serve.traffic import bodies


async def run(url: str, rate: float, seconds: float, payloads: list[bytes], timeout: float):
    """``[(departure s, status or 0 for no answer, latency ms), ...]`` for every request."""
    import httpx2

    limits = httpx2.Limits(max_connections=2000, max_keepalive_connections=2000)
    headers = {"Content-Type": "application/json"}
    async with httpx2.AsyncClient(limits=limits, timeout=timeout) as client:

        async def one(i: int, departure: float) -> tuple[float, int, float]:
            started = time.perf_counter()
            try:
                answer = await client.post(f"{url}/predict", content=payloads[i % len(payloads)],
                                           headers=headers)  # fmt: skip
                status = answer.status_code
            except httpx2.HTTPError:
                status = 0
            return departure, status, (time.perf_counter() - started) * 1000

        await client.get(f"{url}/health/ready")  # one connection opened before the clock
        tasks, origin = [], time.perf_counter()
        for i in range(int(rate * seconds)):
            departure = i / rate
            delay = origin + departure - time.perf_counter()
            if delay > 0:
                await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(one(i, departure)))
        return await asyncio.gather(*tasks), time.perf_counter() - origin


def report(results, elapsed: float, rate: float, seconds: float, slices: int = 4) -> None:
    departures = np.array([r[0] for r in results])
    status = np.array([r[1] for r in results])
    ms = np.array([r[2] for r in results])
    ok = status == 200
    counts = ", ".join(f"{s if s else 'no answer'}: {int((status == s).sum())} "
                       f"({(status == s).mean():.1%})" for s in sorted(set(status)))  # fmt: skip
    print(f"rate {rate:g}/s for {seconds:g} s: {len(results)} requests | {counts}")
    if ok.any():
        print(f"latency of the 200 answers: p50 {np.percentile(ms[ok], 50):.1f} ms, "
              f"p99 {np.percentile(ms[ok], 99):.1f} ms")  # fmt: skip
    edges = np.linspace(0, seconds, slices + 1)
    parts = []
    for low, high in zip(edges[:-1], edges[1:], strict=True):
        part = ms[(departures >= low) & (departures < high)]
        if len(part):
            parts.append(f"{low:.0f}-{high:.0f} s p50 {np.percentile(part, 50):.0f} ms")
    print("latency of all answers, by departure: " + " | ".join(parts))
    print(f"served: {ok.sum() / elapsed:.0f} successful answers/s ({elapsed:.1f} s until the "
          f"last answer)")  # fmt: skip


def main() -> None:
    parser = argparse.ArgumentParser(description="Open-loop load test of the API")
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--rate", type=float, required=True, help="requests per second")
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--timeout", type=float, default=30.0, help="seconds, per request")
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    payloads = bodies(args.data)
    results, elapsed = asyncio.run(run(args.url, args.rate, args.seconds, payloads, args.timeout))
    report(results, elapsed, args.rate, args.seconds)


if __name__ == "__main__":
    main()
