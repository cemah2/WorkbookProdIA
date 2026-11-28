"""P04 · Port a pandas computation to Polars, in lazy mode (P04.8).

Complete daily_quality_polars in YOUR copy (mon_travail/P04_donnees/katas/polars_port.py),
then run:

    python -m pytest modules/P04_donnees/tests/test_polars_port.py -q
"""

from __future__ import annotations

import pandas as pd
import polars as pl


def daily_quality_pandas(events: pd.DataFrame) -> pd.DataFrame:
    """Provided: the daily quality report of each line, in pandas (the reference behaviour).

    Only the valid events are kept: confidence between 0 and 1 (both included) and
    latency_ms >= 0. Then, per day (the UTC date of ts) and line:
    n_events, mean_confidence, low_conf_share (the share of events whose confidence is
    below 0.6) and max_latency_ms. Rows ordered by day, then line_id.
    """
    valid = events[events["confidence"].between(0, 1) & (events["latency_ms"] >= 0)]
    valid = valid.assign(
        day=valid["ts"].dt.date,
        low_conf=(valid["confidence"] < 0.6).astype(float),
    )
    report = (
        valid.groupby(["day", "line_id"], as_index=False)
        .agg(
            n_events=("event_id", "size"),
            mean_confidence=("confidence", "mean"),
            low_conf_share=("low_conf", "mean"),
            max_latency_ms=("latency_ms", "max"),
        )
        .sort_values(["day", "line_id"], ignore_index=True)
    )
    return report


def daily_quality_polars(events: pl.LazyFrame) -> pl.DataFrame:
    """The same report as daily_quality_pandas, computed with Polars.

    Parameters
    ----------
    events : pl.LazyFrame
        The events, in LAZY mode (pl.scan_parquet(...) gives one; so does df.lazy()), with
        the same columns as in pandas; ts is a datetime in UTC.

    Returns
    -------
    pl.DataFrame
        An EAGER DataFrame (call .collect() once, at the end), with the columns
        day (a pl.Date), line_id, n_events, mean_confidence, low_conf_share,
        max_latency_ms, and the same rows as daily_quality_pandas, in the same order.
        Beware: since Polars 2.0, a lazy group_by does not keep any row order.
    """
    raise NotImplementedError("P04.8")
