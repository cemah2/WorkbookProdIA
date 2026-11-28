"""P06 · Percentiles of latency and throughput (P06.9, reference)."""

import math
from collections.abc import Sequence


def percentile(values: Sequence[float], q: float) -> float:
    """The q-th percentile of values, linear interpolation (NumPy's default method)."""
    if len(values) == 0:  # len(), not `not values`: a NumPy array has no truth value
        raise ValueError("percentile of an empty sequence")
    if not 0 <= q <= 100:
        raise ValueError(f"q must be between 0 and 100, got {q}")
    ordered = sorted(float(v) for v in values)  # a sorted COPY: the input is left untouched
    position = q / 100 * (len(ordered) - 1)  # positions 0 .. n - 1
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    fraction = position - low
    return ordered[low] + (ordered[high] - ordered[low]) * fraction


def summarize(latencies_s: Sequence[float], duration_s: float) -> dict[str, float]:
    """Count, mean, p50, p95, p99 and max in milliseconds, and the throughput (see the stub)."""
    if len(latencies_s) == 0:
        raise ValueError("no latency to summarize")
    if any(not math.isfinite(x) or x < 0 for x in latencies_s):
        raise ValueError("latencies must be finite numbers >= 0 (in seconds)")
    if not duration_s > 0:
        raise ValueError(f"duration_s must be > 0, got {duration_s}")
    ms = [1000.0 * float(x) for x in latencies_s]
    return {
        "count": float(len(ms)),
        "mean_ms": sum(ms) / len(ms),
        "p50_ms": percentile(ms, 50),
        "p95_ms": percentile(ms, 95),
        "p99_ms": percentile(ms, 99),
        "max_ms": max(ms),
        "throughput_rps": len(ms) / duration_s,
    }
