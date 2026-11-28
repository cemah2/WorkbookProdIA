"""P04 · Statistics of a CSV too big for memory, read by chunks (P04.10).

Complete stats_by_line in YOUR copy (mon_travail/P04_donnees/katas/chunks.py), then run:

    python -m pytest modules/P04_donnees/tests/test_chunks.py -q
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def stats_by_line(path: Path, chunksize: int = 100_000) -> pd.DataFrame:
    """Number of events and mean latency of each line, without loading the whole file.

    Parameters
    ----------
    path : Path
        A CSV file of TriVision events (columns as in events.csv, P04 §1).
    chunksize : int, default 100_000
        Number of rows read at a time.

    Returns
    -------
    pd.DataFrame
        Columns line_id, n_events, mean_latency_ms; one row per line_id; ordered by line_id,
        with a default index (0, 1, 2...). mean_latency_ms is the exact mean over the whole
        file (not rounded).

    Notes
    -----
    - Read the file with pd.read_csv(path, usecols=[...], chunksize=chunksize): only the two
      useful columns, chunksize rows at a time. The tests check both.
    - Beware: the mean of the means of the chunks is NOT the mean of the file (the chunks
      do not contain the same number of rows of each line). Keep sums and counts.
    """
    raise NotImplementedError("P04.10")
