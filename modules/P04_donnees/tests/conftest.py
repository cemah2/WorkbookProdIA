"""Data shared by the P04 tests: a small, clean table of TriVision events."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


def make_events(n: int = 600, seed: int = 0, days: int = 4) -> pd.DataFrame:
    """Valid TriVision events, sorted by ts (dtypes as read by pd.read_csv)."""
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2026-03-02", tz="UTC")
    seconds = np.sort(rng.integers(0, days * 86400, n))
    checked = rng.random(n) < 0.2
    checked_class = rng.integers(1, 9, n).astype("float64")
    checked_class[~checked] = np.nan
    events = pd.DataFrame(
        {
            "event_id": np.arange(1, n + 1, dtype="int64"),
            "ts": start + pd.to_timedelta(seconds, unit="s"),
            "line_id": rng.choice([1, 2, 3, 4], n, p=[0.3, 0.3, 0.25, 0.15]).astype("int64"),
            "class_id": rng.integers(1, 9, n).astype("int64"),
            "confidence": np.round(rng.beta(8, 2, n), 4),
            "latency_ms": np.round(rng.gamma(4.0, 6.0, n), 2),
            "weight_g": np.round(rng.uniform(5, 300, n), 1),
            "checked_class_id": checked_class,
        }
    )
    events.loc[rng.random(n) < 0.05, "weight_g"] = np.nan  # legitimate missing weights
    return events


@pytest.fixture
def sample_events():
    """Return a builder: ``sample_events(n=600, seed=0, days=4)`` gives a fresh DataFrame."""
    return make_events
