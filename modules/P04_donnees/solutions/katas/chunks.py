"""P04 · Statistics of a CSV too big for memory, read by chunks (P04.10, reference)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def stats_by_line(path: Path, chunksize: int = 100_000) -> pd.DataFrame:
    """Number of events and mean latency of each line, without loading the whole file."""
    partials = []
    reader = pd.read_csv(path, usecols=["line_id", "latency_ms"], chunksize=chunksize)
    for chunk in reader:  # only `chunksize` rows in memory at a time
        partials.append(chunk.groupby("line_id")["latency_ms"].agg(["sum", "count"]))
    # Combine sums and counts (never means): the result is the exact mean of the file.
    total = pd.concat(partials).groupby(level=0).sum()
    result = pd.DataFrame(
        {
            "line_id": total.index,
            "n_events": total["count"].to_numpy(),
            "mean_latency_ms": (total["sum"] / total["count"]).to_numpy(),
        }
    )
    return result.sort_values("line_id", ignore_index=True)
