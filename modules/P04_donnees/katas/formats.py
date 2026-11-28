"""P04 · A Parquet dataset partitioned by day (P04.11).

Complete write_partitioned and read_day in YOUR copy (mon_travail/P04_donnees/katas/
formats.py), then run:

    python -m pytest modules/P04_donnees/tests/test_formats.py -q
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def write_partitioned(events: pd.DataFrame, root: Path) -> None:
    """Write the events as a Parquet dataset partitioned by day.

    Parameters
    ----------
    events : pd.DataFrame
        TriVision events; ts is a datetime64[ns, UTC] column.
    root : Path
        The folder of the dataset (created if needed).

    Notes
    -----
    - Add a column day: the UTC date of ts, as text 'YYYY-MM-DD'.
    - One sub-folder per day, in the "Hive" style: root/day=2026-03-02/, root/day=2026-03-03/...
      (the file names inside do not matter). DataFrame.to_parquet(root,
      partition_cols=["day"]) does exactly that.
    - Compress with zstd.
    """
    raise NotImplementedError("P04.11")


def read_day(root: Path, day: str, columns: list[str]) -> pd.DataFrame:
    """Read the rows of ONE day, and only some columns, from the dataset of write_partitioned.

    Parameters
    ----------
    root : Path
        The folder written by write_partitioned.
    day : str
        The day, as 'YYYY-MM-DD'.
    columns : list of str
        The columns to read (without day).

    Returns
    -------
    pd.DataFrame
        Exactly these columns, in this order, and the rows of that day ordered by event_id,
        with a default index. Only the folder of that day may be read: the other partitions
        are never opened (pd.read_parquet(root, columns=..., filters=[("day", "==", day)])).
    """
    raise NotImplementedError("P04.11")
