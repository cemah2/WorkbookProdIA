"""P17 lab · The cost of attention on CPU: YOUR hand-written GQA (P17.7) against SDPA (provided).

    python attention_cost.py                     # T = 512, 1024, 2048, 4096
    python attention_cost.py --lengths 1024 8192 # 8192 needs about 7 GB for the hand-written one

For each length T, one causal attention of 8 query heads and 2 key/value heads of size 64
(one sequence, float32), in a fresh Python process each time: once with your
``grouped_query_attention``, which builds the scores (8, T, T) and their softmax, and once with
``F.scaled_dot_product_attention``, which on CPU uses PyTorch's FlashAttention-style kernel
(by blocks, P17 §4). The script prints the time (median of 3 calls after one warm-up call),
the extra peak memory of the process during the first call (``ru_maxrss``, in MiB), and the
size of ONE (8, T, T) float32 matrix, for comparison.
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import subprocess
import sys
import time

HEADS, KV_HEADS, HEAD_DIM = 8, 2, 64


def child(impl: str, length: int, threads: int) -> None:
    import torch  # noqa: PLC0415 (each measure in its own process)
    import torch.nn.functional as F  # noqa: PLC0415
    from nanollm import grouped_query_attention  # noqa: PLC0415 (your kata, via nanollm's path)

    if threads:
        torch.set_num_threads(threads)
    torch.manual_seed(0)
    q = torch.randn(1, HEADS, length, HEAD_DIM)
    k = torch.randn(1, KV_HEADS, length, HEAD_DIM)
    v = torch.randn(1, KV_HEADS, length, HEAD_DIM)
    if impl == "kata":

        def run():
            return grouped_query_attention(q, k, v, causal=True)
    else:

        def run():
            return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)

    before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # KiB on Linux
    run()
    extra = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - before) / 1024
    times = []
    for _ in range(3):
        t0 = time.perf_counter()
        run()
        times.append(time.perf_counter() - t0)
    print(json.dumps({"seconds": statistics.median(times), "extra_mib": extra}))


def measure(impl: str, length: int, threads: int) -> dict:
    out = subprocess.run(
        [sys.executable, __file__, "--child", impl, str(length), str(threads)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(out.stdout.strip().splitlines()[-1])


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "--child":
        child(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
        return
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--threads", type=int, default=0)
    args = parser.parse_args()
    print(
        f"causal attention, {HEADS} query heads, {KV_HEADS} kv heads, head size {HEAD_DIM}, float32"
    )
    print(
        f"{'T':>6} {'one (8,T,T) matrix':>19} {'kata: time':>11} {'kata: memory':>13} "
        f"{'SDPA: time':>11} {'SDPA: memory':>13}"
    )
    for length in args.lengths:
        matrix = HEADS * length * length * 4 / 2**20
        kata = measure("kata", length, args.threads)
        sdpa = measure("sdpa", length, args.threads)
        print(
            f"{length:6d} {matrix:15.0f} MiB {kata['seconds']:9.3f} s {kata['extra_mib']:9.0f} MiB "
            f"{sdpa['seconds']:9.3f} s {sdpa['extra_mib']:9.0f} MiB"
        )


if __name__ == "__main__":
    main()
