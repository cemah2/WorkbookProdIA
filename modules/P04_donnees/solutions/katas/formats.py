"""P04 · A Parquet dataset partitioned by day (P04.11, reference)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_partitioned(events: pd.DataFrame, root: Path) -> None:
    """Write the events as a Parquet dataset partitioned by day (see the stub)."""
    with_day = events.assign(day=events["ts"].dt.strftime("%Y-%m-%d"))
    with_day.to_parquet(root, partition_cols=["day"], compression="zstd", index=False)


def read_day(root: Path, day: str, columns: list[str]) -> pd.DataFrame:
    """Read the rows of one day, and only some columns (see the stub)."""
    # The filter on the partition column is applied to the folder names: the other days
    # are pruned before any file is opened ("partition pruning").
    df = pd.read_parquet(root, columns=columns, filters=[("day", "==", day)])
    return df.sort_values("event_id", ignore_index=True)[columns]
