"""P09 · A correct stopwatch: warm-up, synchronization, several runs, the median (P09.7).

``t0 = time.time(); f(); print(time.time() - t0)`` lies in three ways: the first call pays
for one-off costs (memory allocation, caches, compilation), one run is noisy, and on a GPU
the call returns before the computation is done. This kata measures properly; the lab
(roofline.py) and your own benchmarks use it.

Run the tests:
    python -m pytest modules/P09_entrainer_vite/tests/test_timer.py -q
"""

import statistics
import time
from collections.abc import Callable
from typing import Any

import torch


def no_sync() -> None:
    """Provided: the synchronization of a CPU, which has nothing to wait for."""


def sync_for(device: str | torch.device) -> Callable[[], None]:
    """The function that waits until ``device`` has finished its queued work.

    Returns ``torch.cuda.synchronize`` for a CUDA device (``"cuda"``, ``"cuda:0"``,
    ``torch.device("cuda", 1)``…), and ``no_sync`` for any other device (``"cpu"``…).
    It returns the function, it does not call it.
    """
    return torch.cuda.synchronize if torch.device(device).type == "cuda" else no_sync


def benchmark(
    fn: Callable[[], Any],
    *,
    warmup: int = 3,
    repeats: int = 10,
    sync: Callable[[], None] = no_sync,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, Any]:
    """Time ``fn()`` properly.

    1. Call ``fn()`` ``warmup`` times, without timing (one-off costs are paid there).
    2. Then ``repeats`` timed runs; each one is exactly: ``sync()``, ``start = clock()``,
       ``fn()``, ``sync()``, ``end = clock()``, and its duration is ``end - start``.

    ``sync`` waits for the device (``sync_for(device)``); ``clock`` reads the time in
    seconds (``time.perf_counter`` by default; the tests give a fake clock).

    Returns:
        A dict with ``"times"`` (the list of the ``repeats`` durations, in order),
        ``"median"``, ``"min"``, ``"mean"`` and ``"std"`` (``statistics.pstdev``, 0 for a
        single run), all in seconds.

    Raises:
        ValueError: if ``repeats < 1`` or ``warmup < 0``.
    """
    if repeats < 1 or warmup < 0:
        raise ValueError(f"need repeats >= 1 and warmup >= 0, got {repeats} and {warmup}")
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeats):
        sync()  # the device must be idle before we start the clock
        start = clock()
        fn()
        sync()  # and must have finished fn's work before we stop it
        times.append(clock() - start)
    return {
        "times": times,
        "median": statistics.median(times),
        "min": min(times),
        "mean": statistics.fmean(times),
        "std": statistics.pstdev(times),
    }
