"""P04 · A cleaning step that lets corrupted events through (P04.13, reference)."""

from __future__ import annotations

import pandas as pd

KNOWN_LINES = [1, 2, 3, 4]


def clean_events(events: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Remove the corrupted events before they are used (see the stub for the rules).

    Three bugs fixed:
    - drop_duplicates() compared whole rows: a re-sent event differs by its ts, so it was
      kept; the identity of an event is its event_id (subset=, keep="first" after the sort);
    - `|` (or) instead of `&` (and): every confidence is >= 0 OR <= 1, so nothing was removed;
    - `> -1` let small negative latencies (-0.5) through: the rule is `>= 0`.
    """
    ordered = events.sort_values(["ts", "event_id"])
    clean = ordered.drop_duplicates(subset="event_id", keep="first")
    valid = (
        clean["confidence"].between(0, 1)
        & (clean["latency_ms"] >= 0)
        & clean["line_id"].isin(KNOWN_LINES)
        & (clean["ts"] <= now)
    )
    return clean[valid].reset_index(drop=True)
