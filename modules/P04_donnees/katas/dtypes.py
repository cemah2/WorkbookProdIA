"""P04 · Make a DataFrame lighter by choosing its dtypes (P04.12).

Complete optimize_dtypes in YOUR copy (mon_travail/P04_donnees/katas/dtypes.py), then run:

    python -m pytest modules/P04_donnees/tests/test_dtypes.py -q
"""

from __future__ import annotations

import pandas as pd


def optimize_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Return a COPY of df with lighter dtypes, and the same values.

    Rules, column by column:
    - integer columns: the smallest integer type that holds their values
      (pd.to_numeric(col, downcast="integer"): int8, int16, int32 or int64);
    - float columns: float32 (about 7 significant digits: enough for measurements);
    - text columns (dtype object) whose number of distinct values is at most half the
      number of rows: category;
    - every other column is left unchanged.

    df itself must not be modified.

    Examples
    --------
    >>> import pandas as pd
    >>> df = pd.DataFrame({"line_id": [1, 2, 2, 4], "site": ["Lyon", "Lyon", "Lyon", "Grenoble"]})
    >>> [str(t) for t in optimize_dtypes(df).dtypes]
    ['int8', 'category']
    """
    raise NotImplementedError("P04.12")
