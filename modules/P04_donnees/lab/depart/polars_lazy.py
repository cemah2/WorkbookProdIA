"""P04 lab, part D: Polars in lazy mode, and its query plan.

Usage:
    python polars_lazy.py /data/trivision
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import polars as pl


def main(root: Path) -> None:
    query = (
        pl.scan_parquet(root / "events.parquet")  # nothing is read yet
        .filter(pl.col("confidence").is_between(0, 1) & (pl.col("latency_ms") >= 0))
        .group_by("line_id")
        .agg(n_events=pl.len(), p95_latency_ms=pl.col("latency_ms").quantile(0.95))
        .sort("line_id")
    )
    print(query.explain())  # the optimised plan: what Polars WILL do
    start = time.perf_counter()
    result = query.collect()  # now the file is read, with the plan above
    print(f"collect: {time.perf_counter() - start:.3f} s")
    print(result)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "/data/trivision"))
