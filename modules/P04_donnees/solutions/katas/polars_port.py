"""P04 · Port a pandas computation to Polars, in lazy mode (P04.8, reference)."""

from __future__ import annotations

import pandas as pd
import polars as pl


def daily_quality_pandas(events: pd.DataFrame) -> pd.DataFrame:
    """Provided: the daily quality report of each line, in pandas (the reference behaviour).

    See the stub (katas/polars_port.py).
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
    """The same report as daily_quality_pandas, computed with Polars (lazy, one collect)."""
    return (
        events.filter(pl.col("confidence").is_between(0, 1) & (pl.col("latency_ms") >= 0))
        .with_columns(day=pl.col("ts").dt.date())
        .group_by("day", "line_id")
        .agg(
            n_events=pl.len(),
            mean_confidence=pl.col("confidence").mean(),
            low_conf_share=(pl.col("confidence") < 0.6).mean(),
            max_latency_ms=pl.col("latency_ms").max(),
        )
        .sort("day", "line_id")  # a lazy group_by gives its groups in any order
        .collect()
    )
