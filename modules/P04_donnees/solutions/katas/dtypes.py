"""P04 · Make a DataFrame lighter by choosing its dtypes (P04.12, reference)."""

from __future__ import annotations

import pandas as pd
from pandas.api import types


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with lighter dtypes, and the same values (see the stub)."""
    out = df.copy()  # never modify the caller's DataFrame
    for name in out.columns:
        col = out[name]
        if types.is_bool_dtype(col):
            continue  # already 1 byte: nothing to gain
        if types.is_integer_dtype(col):
            out[name] = pd.to_numeric(col, downcast="integer")
        elif types.is_float_dtype(col):
            out[name] = col.astype("float32")
        elif types.is_object_dtype(col) and col.nunique(dropna=False) <= len(col) / 2:
            out[name] = col.astype("category")
    return out
