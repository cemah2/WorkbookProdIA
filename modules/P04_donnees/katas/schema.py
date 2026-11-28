"""P04 · A validation schema for the TriVision events, with pandera (P04.9).

Complete events_schema in YOUR copy (mon_travail/P04_donnees/katas/schema.py), then run:

    python -m pytest modules/P04_donnees/tests/test_schema.py -q
"""

from __future__ import annotations

import pandera.pandas as pa

KNOWN_LINES = [1, 2, 3, 4]
CLASS_IDS = [1, 2, 3, 4, 5, 6, 7, 8]


def events_schema() -> pa.DataFrameSchema:
    """The schema that every batch of events must respect before it is used.

    The DataFrame has exactly these columns (strict: no other column), with these dtypes
    (those of pd.read_csv(..., parse_dates=["ts"])) and rules:

    =================  ======================  ============================================
    column             dtype                   rules
    =================  ======================  ============================================
    event_id           int64                   unique (no event twice)
    ts                 datetime64[ns, UTC]     not after 2030-01-01 (no date in the future)
    line_id            int64                   one of KNOWN_LINES
    class_id           int64                   one of CLASS_IDS
    confidence         float64                 between 0 and 1, both included
    latency_ms         float64                 >= 0
    weight_g           float64                 >= 0; may be missing (NaN)
    checked_class_id   float64                 one of CLASS_IDS; may be missing (NaN)
    =================  ======================  ============================================

    Only weight_g and checked_class_id may contain missing values.

    Returns
    -------
    pa.DataFrameSchema
        schema.validate(df, lazy=True) returns df if it respects every rule, and raises
        pandera.errors.SchemaErrors (listing all the failures) otherwise.

    Examples
    --------
    pa.Column(float, pa.Check.ge(0), nullable=True) is a column of floats >= 0 that may
    contain NaN; pa.Check.isin([...]), pa.Check.between(a, b) and pa.Check.le(x) are other
    checks; pa.DataFrameSchema({...}, strict=True) refuses extra columns.
    """
    raise NotImplementedError("P04.9")
