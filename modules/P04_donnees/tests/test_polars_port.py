"""Tests of P04.8 (modules/P04_donnees/katas/polars_port.py): a pandas report in Polars.

The oracle is the provided pandas function, daily_quality_pandas."""

import numpy as np
import pandas as pd
import pytest

pl = pytest.importorskip("polars", reason="Polars nécessaire (uv pip install -r requirements.txt)")

COLUMNS = ["day", "line_id", "n_events", "mean_confidence", "low_conf_share", "max_latency_ms"]


def with_defects(df):
    df = df.copy()
    df.loc[[3, 40], "confidence"] = 1.7
    df.loc[[7, 41], "latency_ms"] = -1.0
    return df


def report(kata, events):
    m = kata("polars_port")
    result = m.daily_quality_polars(pl.from_pandas(events).lazy())
    if not isinstance(result, pl.DataFrame):
        pytest.fail(
            f"type du résultat : attendu un pl.DataFrame (après .collect()), obtenu "
            f"{type(result).__name__}",
            pytrace=False,
        )
    return m, result


def test_columns_and_types(kata, sample_events):
    _, result = report(kata, with_defects(sample_events()))
    if result.columns != COLUMNS:
        pytest.fail(f"colonnes : attendu {COLUMNS}, obtenu {result.columns}", pytrace=False)
    if result.schema["day"] != pl.Date:
        pytest.fail(
            f"colonne day : attendu le type pl.Date, obtenu {result.schema['day']}", pytrace=False
        )


def test_same_values_as_pandas(kata, sample_events):
    events = with_defects(sample_events(n=900, seed=3))
    m, result = report(kata, events)
    expected = m.daily_quality_pandas(events)
    if result.height != len(expected):
        pytest.fail(
            f"nombre de lignes : attendu {len(expected)} (une par jour et par ligne, événements "
            f"valides seulement), obtenu {result.height}",
            pytrace=False,
        )
    got = result.to_pandas()
    for col in COLUMNS[1:]:
        if not np.allclose(got[col].to_numpy(float), expected[col].to_numpy(float)):
            pytest.fail(
                f"colonne {col} : attendu {expected[col].round(4).tolist()[:6]}…, obtenu "
                f"{got[col].round(4).tolist()[:6]}…",
                pytrace=False,
            )
    got_days = [str(pd.Timestamp(d).date()) for d in got["day"]]
    if got_days != [str(d) for d in expected["day"]]:
        pytest.fail(
            f"colonne day : attendu {[str(d) for d in expected['day']][:4]}…, "
            f"obtenu {got_days[:4]}…",
            pytrace=False,
        )


def test_order_is_explicit(kata, sample_events):
    """Rows ordered by day then line_id, whatever the order of the input."""
    events = sample_events(n=900, seed=5).sample(frac=1.0, random_state=1)  # shuffled
    _, result = report(kata, events)
    keys = list(zip(result["day"].to_list(), result["line_id"].to_list(), strict=True))
    if keys != sorted(keys):
        pytest.fail(
            f"ordre des lignes : attendu trié par day puis line_id, obtenu {keys[:5]}…",
            pytrace=False,
        )
