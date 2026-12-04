"""P11 · Latency and throughput for several batch sizes, and the batch size to serve (P11.8).

A served model answers requests: what matters is the latency of each call (its median, and
its tail: p95, p99) and the number of images per second. A bigger batch raises the
throughput, and the latency of every call with it (P11 §1). This kata measures both for
several batch sizes; the lab (bench_cpu.py) measures every variant of the TriVision model
with your functions.

Run the tests:
    python -m pytest modules/P11_optimiser_inference/tests/test_bench.py -q
"""

import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np


def latency_profile(
    run: Callable[[int], Any],
    batch_sizes: Sequence[int],
    *,
    warmup: int = 5,
    iters: int = 50,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[int, dict[str, float]]:
    """Measure ``run(batch_size)`` for every batch size, in the order given.

    For each batch size ``b``:
    1. call ``run(b)`` ``warmup`` times, without timing;
    2. then ``iters`` timed calls: ``start = clock()``, ``run(b)``, ``end = clock()``; the
       latency of the call is ``end - start`` seconds.

    ``run(b)`` processes one batch of ``b`` images (it prepares nothing itself: build the
    inputs before). ``clock`` gives seconds (``time.perf_counter``; the tests give a fake).

    Returns:
        ``{b: stats}`` with, for each ``b``, a dict of floats:
        ``"p50_ms"``, ``"p95_ms"``, ``"p99_ms"`` (percentiles of the ``iters`` latencies, in
        milliseconds, ``np.percentile`` with its default linear method), ``"mean_ms"``, and
        ``"images_per_s"`` = ``b * iters / (sum of the latencies in seconds)``.

    Raises:
        ValueError: if ``batch_sizes`` is empty or holds a value < 1, if ``iters < 1`` or
            ``warmup < 0``.
    """
    if not batch_sizes or min(batch_sizes) < 1:
        raise ValueError(f"batch sizes must be >= 1, got {list(batch_sizes)}")
    if iters < 1 or warmup < 0:
        raise ValueError(f"need iters >= 1 and warmup >= 0, got iters={iters}, warmup={warmup}")
    profile = {}
    for b in batch_sizes:
        for _ in range(warmup):
            run(b)
        seconds = []
        for _ in range(iters):
            start = clock()
            run(b)
            seconds.append(clock() - start)
        ms = np.asarray(seconds) * 1000
        p50, p95, p99 = np.percentile(ms, [50, 95, 99])
        profile[b] = {
            "p50_ms": float(p50),
            "p95_ms": float(p95),
            "p99_ms": float(p99),
            "mean_ms": float(ms.mean()),
            "images_per_s": b * iters / float(np.sum(seconds)),
        }
    return profile


def best_batch_size(profile: dict[int, dict[str, float]], p99_budget_ms: float) -> int | None:
    """The batch size with the highest ``images_per_s`` among those whose ``p99_ms`` is at
    most ``p99_budget_ms``; on a tie of throughput, the smaller batch. ``None`` if no batch
    size meets the budget.

    Example: with p99 of 6, 9 and 30 ms and throughputs of 200, 500 and 900 images/s for
    batches 1, 4 and 16, a budget of 10 ms gives 4; a budget of 5 ms gives None.
    """
    ok = [b for b, stats in profile.items() if stats["p99_ms"] <= p99_budget_ms]
    if not ok:
        return None
    return max(sorted(ok), key=lambda b: profile[b]["images_per_s"])


def budget_report(profile: dict[int, dict[str, float]], p99_budget_ms: float) -> list[str]:
    """One line per batch size, in increasing order, for the lab's table:

    ``"b=4: p50 3.10 ms, p99 9.00 ms, 500 img/s, ok"`` (two decimals for the milliseconds, the
    throughput rounded to an integer), ending with ``"over budget"`` instead of ``"ok"`` when
    ``p99_ms > p99_budget_ms``.
    """
    lines = []
    for b in sorted(profile):
        s = profile[b]
        verdict = "ok" if s["p99_ms"] <= p99_budget_ms else "over budget"
        lines.append(f"b={b}: p50 {s['p50_ms']:.2f} ms, p99 {s['p99_ms']:.2f} ms, "
                     f"{s['images_per_s']:.0f} img/s, {verdict}")  # fmt: skip
    return lines
