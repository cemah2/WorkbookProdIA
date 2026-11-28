"""P04 · A join that duplicates rows (P04.14). Fix YOUR copy
(mon_travail/P04_donnees/katas/join_bug.py), then run:

    python -m pytest modules/P04_donnees/tests/test_join_bug.py -q
"""

from __future__ import annotations

import pandas as pd


def events_with_class_names(events: pd.DataFrame, classes: pd.DataFrame) -> pd.DataFrame:
    """Add to each event the current name of its class.

    Parameters
    ----------
    events : pd.DataFrame
        TriVision events (at least event_id and class_id).
    classes : pd.DataFrame
        The HISTORY of the class names: columns class_id, name, valid_from (a date). A class
        that was renamed has one row per name; its current name is the one with the most
        recent valid_from.

    Returns
    -------
    pd.DataFrame
        The columns of events plus a column name (the current name of the class): exactly
        one row per event, in the order of events, with a default index. An event whose
        class_id is not in classes is kept, with a missing name.
    """
    merged = events.merge(classes[["class_id", "name"]], on="class_id", how="left")
    return merged.reset_index(drop=True)
