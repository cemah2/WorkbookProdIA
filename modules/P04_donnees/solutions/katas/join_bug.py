"""P04 · A join that duplicates rows (P04.14, reference)."""

from __future__ import annotations

import pandas as pd


def events_with_class_names(events: pd.DataFrame, classes: pd.DataFrame) -> pd.DataFrame:
    """Add to each event the current name of its class (see the stub).

    The bug: classes holds several rows for a renamed class, and a join copies an event
    once per matching row. Keep one row per class_id (the most recent) BEFORE joining, and
    let pandas check the relation: validate="many_to_one" raises an error if the right
    table still has a duplicate key.
    """
    current = classes.sort_values("valid_from").drop_duplicates(subset="class_id", keep="last")[
        ["class_id", "name"]
    ]
    merged = events.merge(current, on="class_id", how="left", validate="many_to_one")
    return merged.reset_index(drop=True)
