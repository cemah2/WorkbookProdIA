"""P04 · A cleaning step that lets corrupted events through (P04.13). Fix YOUR copy
(mon_travail/P04_donnees/katas/clean_pipeline.py), then run:

    python -m pytest modules/P04_donnees/tests/test_clean_pipeline.py -q
"""

from __future__ import annotations

import pandas as pd

KNOWN_LINES = [1, 2, 3, 4]


def clean_events(events: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Remove the corrupted events before they are used.

    Rules (an event that breaks one of them is removed):
    1. event_id is unique: a re-sent event (same event_id, logged again a few milliseconds
       later, so with another ts) is kept only once, its first occurrence (smallest ts);
    2. confidence is between 0 and 1, both included;
    3. latency_ms is >= 0;
    4. line_id is one of KNOWN_LINES;
    5. ts is not after `now`.

    A missing weight_g is NOT a defect: those events are kept.

    Parameters
    ----------
    events : pd.DataFrame
        TriVision events (columns as in events.csv, ts as datetime64[ns, UTC]).
    now : pd.Timestamp
        The current time (UTC).

    Returns
    -------
    pd.DataFrame
        The valid events, ordered by ts then event_id, with a default index. events itself
        is not modified.
    """
    clean = events.sort_values(["ts", "event_id"]).drop_duplicates()
    clean = clean[(clean["confidence"] >= 0) | (clean["confidence"] <= 1)]
    clean = clean[clean["latency_ms"] > -1]
    clean = clean[clean["line_id"].isin(KNOWN_LINES)]
    clean = clean[clean["ts"] <= now]
    return clean.reset_index(drop=True)
