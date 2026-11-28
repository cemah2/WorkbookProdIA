"""P06 · Percentiles of latency and throughput (P06.9).

Complete percentile and summarize in YOUR copy (mon_travail/P06_servir/katas/latency.py),
WITHOUT NumPy (the tests use np.percentile as the reference), then run:

    python -m pytest modules/P06_servir/tests/test_latency.py -q

The lab (bench_latency.py) summarizes with your function the latencies of real requests.
"""

from collections.abc import Sequence


def percentile(values: Sequence[float], q: float) -> float:
    """Return the q-th percentile of values, with linear interpolation.

    The method of NumPy's np.percentile (default, method="linear", workbookIA ch. 2): sort
    the n values, place them at positions 0, 1, ..., n - 1; the percentile q is at
    position q / 100 * (n - 1), interpolated between the two neighbouring values.

    Parameters
    ----------
    values : sequence of floats
        A list, a tuple or a 1-D NumPy array, not empty. It is NOT modified.
    q : float
        Between 0 and 100, both included (0 gives the minimum, 100 the maximum).

    Raises
    ------
    ValueError
        If values is empty, or q is outside [0, 100].

    Example
    -------
    >>> percentile([2, 4, 4, 4, 5, 5, 7, 9], 90)   # position 6.3: 7 + 0.3 * (9 - 7)
    7.6
    """
    raise NotImplementedError("P06.9")


def summarize(latencies_s: Sequence[float], duration_s: float) -> dict[str, float]:
    """Summarize the latencies of a load test.

    Parameters
    ----------
    latencies_s : sequence of floats
        The latency of each request, in SECONDS (not empty; each finite and >= 0).
    duration_s : float
        The wall-clock duration of the whole test, in seconds (> 0).

    Returns
    -------
    dict
        Exactly these keys, all floats, latencies converted to MILLISECONDS:
        "count" (number of requests), "mean_ms", "p50_ms", "p95_ms", "p99_ms" (with
        percentile above), "max_ms", and "throughput_rps" = count / duration_s
        (requests per second).

    Raises
    ------
    ValueError
        If latencies_s is empty, contains a negative, infinite or NaN value, or if
        duration_s <= 0.
    """
    raise NotImplementedError("P06.9")
