"""Send N images to the Service and compare the versions that answer (steps H and I).

    python canary_check.py --url http://192.168.1.52:30080 --n 400
    python canary_check.py --url http://192.168.1.52:30080 --n 30 --expect v3   # smoke test

Every answer of the API carries the header X-Model-Version, errors included: the script
counts, per version, the answers, the errors (status 5xx or no answer) and the latency
p95. Then it applies a written rule (decided BEFORE the canary, like the budget of P11 §6):

    the canary may be promoted if its error rate is at most the stable one + 1 point,
    and its p95 at most 1.2 times the stable one (at least 30 answers each).

With ``--expect VERSION`` (a smoke test after a deployment): every answer must come from
that version, without error; exit status 1 otherwise.
"""

import argparse
import base64
import collections
import sys
import time
from pathlib import Path

import numpy as np
import requests

HERE = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description="Traffic split and health of each version")
    parser.add_argument("--url", required=True, help="the Service, e.g. http://<node>:30080")
    parser.add_argument("--n", type=int, default=400, help="requests to send")
    parser.add_argument("--expect", default=None, help="smoke test: the only version allowed")
    args = parser.parse_args()
    images = np.load(HERE / "data" / "val.npz")["images"]
    stats = collections.defaultdict(lambda: {"answers": 0, "errors": 0, "ms": []})
    for i in range(args.n):
        body = {"image": base64.b64encode(images[i % len(images)].tobytes()).decode()}
        started = time.perf_counter()
        try:  # a new connection per request: the Service picks a pod per connection
            answer = requests.post(f"{args.url}/predict", json=body, timeout=10)
            version = answer.headers.get("X-Model-Version", "?")
            failed = answer.status_code >= 500
        except requests.RequestException:
            version, failed = "?", True
        row = stats[version]
        row["answers"] += 1
        row["errors"] += failed
        row["ms"].append((time.perf_counter() - started) * 1000)
    print("version | answers | share | errors | error rate | p95 ms")
    for version, row in sorted(stats.items()):
        print(f"{version:7} | {row['answers']:7d} | {row['answers'] / args.n:5.1%} | "
              f"{row['errors']:6d} | {row['errors'] / row['answers']:10.1%} | "
              f"{np.percentile(row['ms'], 95):6.1f}")  # fmt: skip
    if args.expect:
        ok = set(stats) == {args.expect} and stats[args.expect]["errors"] == 0
        print(f"smoke test {args.expect}: {'OK' if ok else 'FAILED'}")
        return 0 if ok else 1
    versions = sorted((v for v in stats if v != "?"), key=lambda v: (len(v), v))  # v9 < v10
    if len(versions) != 2:
        print(f"decision: none (expected two versions, got {versions})")
        return 0
    old, new = versions  # v1 < v2: the canary is the newer version
    a, b = stats[old], stats[new]
    if min(a["answers"], b["answers"]) < 30:
        print("decision: none (fewer than 30 answers for one version: send more)")
        return 0
    rate = {v: stats[v]["errors"] / stats[v]["answers"] for v in (old, new)}
    p95 = {v: np.percentile(stats[v]["ms"], 95) for v in (old, new)}
    ok = rate[new] <= rate[old] + 0.01 and p95[new] <= 1.2 * p95[old]
    print(
        f"decision: {'PROMOTE' if ok else 'ROLL BACK'} {new} "
        f"(errors {rate[new]:.1%} vs {rate[old]:.1%}, p95 {p95[new]:.1f} vs {p95[old]:.1f} ms)"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
