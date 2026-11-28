"""P04 lab, part B: CSV vs Parquet on the TriVision log (P04.15).

Usage:
    python bench_formats.py /data/trivision
It reads raw/events.csv, writes events.parquet (snappy and zstd) next to raw/, and prints
sizes, times and memory. Each time is the best of 3 runs (the first run also pays for
reading the file from disk into the cache of the OS).
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd


def best_of(n, fn):
    """Run fn n times; return (its last result, the shortest duration in seconds)."""
    best, result = float("inf"), None
    for _ in range(n):
        start = time.perf_counter()
        result = fn()
        best = min(best, time.perf_counter() - start)
    return result, best


def mib(n_bytes: float) -> str:
    return f"{n_bytes / 2**20:7.1f} MiB"


def main(root: Path) -> None:
    csv = root / "raw" / "events.csv"
    snappy, zstd = root / "events_snappy.parquet", root / "events.parquet"

    _, t = best_of(3, lambda: pd.read_csv(csv))
    print(f"read_csv, ts left as text            {t:6.2f} s")
    df, t = best_of(3, lambda: pd.read_csv(csv, parse_dates=["ts"]))
    print(f"read_csv, parse_dates=['ts']         {t:6.2f} s")
    # The pyarrow engine reads with several threads and recognises ISO 8601 dates by
    # itself: do NOT add parse_dates, it would make pandas parse the column again.
    fast, t = best_of(3, lambda: pd.read_csv(csv, engine="pyarrow"))
    print(f"read_csv engine='pyarrow'            {t:6.2f} s   (ts: {fast['ts'].dtype})")
    print(f"rows: {len(df):,}   in memory: {mib(df.memory_usage(deep=True).sum())}")

    _, t = best_of(3, lambda: df.to_parquet(snappy, compression="snappy", index=False))
    print(f"to_parquet snappy                    {t:6.2f} s")
    _, t = best_of(3, lambda: df.to_parquet(zstd, compression="zstd", index=False))
    print(f"to_parquet zstd                      {t:6.2f} s")
    for path in (csv, snappy, zstd):
        print(f"size {path.name:<22} {mib(path.stat().st_size)}")

    _, t = best_of(3, lambda: pd.read_parquet(zstd))
    print(f"read_parquet (all columns)           {t:6.2f} s")
    _, t = best_of(3, lambda: pd.read_csv(csv, usecols=["latency_ms"]))
    print(f"one column from CSV (usecols)        {t:6.2f} s")
    _, t = best_of(3, lambda: pd.read_parquet(zstd, columns=["latency_ms"]))
    print(f"one column from Parquet (columns=)   {t:6.3f} s")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "/data/trivision"))
