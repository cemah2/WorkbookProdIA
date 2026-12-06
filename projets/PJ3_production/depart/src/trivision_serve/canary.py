"""Split of the traffic between versions, the canary decision, and the smoke test (J5).

    uv run python -m trivision_serve.canary --url http://192.168.1.52:30080 --n 400
    uv run python -m trivision_serve.canary --url http://192.168.1.52:30080 --n 30 --expect v3

Every answer of the API carries ``X-Model-Version``, errors included: the script counts, per
version, the answers, the errors (status 5xx or no answer) and the latency p95, then applies
a rule written BEFORE the canary (P12 §4):

    the canary may be promoted if its error rate is at most the stable one + 1 point, and
    its p95 at most 1.2 times the stable one (at least 30 answers each).

With ``--expect VERSION`` (the smoke test after a deployment): every answer must come from
that version, without error; exit code 1 otherwise. Each request opens its own connection:
the Service chooses a pod per connection.
"""

import argparse
import collections
import sys
from pathlib import Path

import numpy as np

from trivision_serve.traffic import bodies


def version_key(version: str) -> tuple[int, str]:
    """v9 before v10: by number, then by text ("?" last)."""
    return (int(version[1:]), version) if version[1:].isdigit() else (10**9, version)


def main() -> int:
    import time

    import httpx2

    parser = argparse.ArgumentParser(description="Traffic split and health of each version")
    parser.add_argument("--url", required=True, help="the Service, e.g. http://<node>:30080")
    parser.add_argument("--n", type=int, default=400, help="requests to send")
    parser.add_argument("--expect", default=None, help="smoke test: the only version allowed")
    parser.add_argument("--data", type=Path, default=Path("data"))
    args = parser.parse_args()
    payloads = bodies(args.data)
    stats = collections.defaultdict(lambda: {"answers": 0, "errors": 0, "ms": []})
    headers = {"Content-Type": "application/json"}
    for i in range(args.n):
        started = time.perf_counter()
        try:  # a new connection per request: the Service picks a pod per connection
            answer = httpx2.post(f"{args.url}/predict", content=payloads[i % len(payloads)],
                                 headers=headers, timeout=10)  # fmt: skip
            version = answer.headers.get("X-Model-Version", "?")
            failed = answer.status_code >= 500
        except httpx2.HTTPError:
            version, failed = "?", True
        row = stats[version]
        row["answers"] += 1
        row["errors"] += failed
        row["ms"].append((time.perf_counter() - started) * 1000)
    print("version | answers | share | errors | error rate | p95 ms")
    for version in sorted(stats, key=version_key):
        row = stats[version]
        print(f"{version:7} | {row['answers']:7d} | {row['answers'] / args.n:5.1%} | "
              f"{row['errors']:6d} | {row['errors'] / row['answers']:10.1%} | "
              f"{np.percentile(row['ms'], 95):6.1f}")  # fmt: skip
    if args.expect:
        ok = set(stats) == {args.expect} and stats[args.expect]["errors"] == 0
        print(f"smoke test {args.expect}: {'OK' if ok else 'FAILED'}")
        return 0 if ok else 1
    versions = sorted((v for v in stats if v != "?"), key=version_key)
    if len(versions) != 2:
        print(f"decision: none (expected two versions, got {versions})")
        return 0
    old, new = versions  # the canary is the newer version
    if min(stats[old]["answers"], stats[new]["answers"]) < 30:
        print("decision: none (fewer than 30 answers for one version: send more)")
        return 0
    rate = {v: stats[v]["errors"] / stats[v]["answers"] for v in (old, new)}
    p95 = {v: np.percentile(stats[v]["ms"], 95) for v in (old, new)}
    ok = rate[new] <= rate[old] + 0.01 and p95[new] <= 1.2 * p95[old]
    print(f"decision: {'PROMOTE' if ok else 'ROLL BACK'} {new} (errors {rate[new]:.1%} vs "
          f"{rate[old]:.1%}, p95 {p95[new]:.1f} vs {p95[old]:.1f} ms)")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
