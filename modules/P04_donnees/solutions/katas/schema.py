"""P04 · A validation schema for the TriVision events, with pandera (P04.9, reference)."""

from __future__ import annotations

import pandas as pd
import pandera.pandas as pa

KNOWN_LINES = [1, 2, 3, 4]
CLASS_IDS = [1, 2, 3, 4, 5, 6, 7, 8]


def events_schema() -> pa.DataFrameSchema:
    """The schema that every batch of events must respect (see the stub for the table)."""
    return pa.DataFrameSchema(
        {
            "event_id": pa.Column("int64", unique=True),
            "ts": pa.Column(
                pd.DatetimeTZDtype("ns", "UTC"),
                pa.Check.le(pd.Timestamp("2030-01-01", tz="UTC")),
            ),
            "line_id": pa.Column("int64", pa.Check.isin(KNOWN_LINES)),
            "class_id": pa.Column("int64", pa.Check.isin(CLASS_IDS)),
            "confidence": pa.Column("float64", pa.Check.between(0, 1)),
            "latency_ms": pa.Column("float64", pa.Check.ge(0)),
            "weight_g": pa.Column("float64", pa.Check.ge(0), nullable=True),
            "checked_class_id": pa.Column("float64", pa.Check.isin(CLASS_IDS), nullable=True),
        },
        strict=True,  # an unexpected column is an error too
    )
