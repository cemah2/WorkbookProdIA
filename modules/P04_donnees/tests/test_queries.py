"""Tests of P04.7 (modules/P04_donnees/katas/queries.py): SQL queries, run with DuckDB.

The expected results are computed independently with pandas (the oracle)."""

import numpy as np
import pandas as pd
import pytest

duckdb = pytest.importorskip(
    "duckdb", reason="DuckDB nécessaire (uv pip install -r requirements.txt)"
)


def make_tables():
    rng = np.random.default_rng(7)
    n = 80
    events = pd.DataFrame(
        {
            "event_id": np.arange(1, n + 1),
            "ts": pd.Timestamp("2026-03-02", tz="UTC")
            + pd.to_timedelta(np.sort(rng.integers(0, 3 * 86400, n)), unit="s"),
            "line_id": rng.choice([1, 2, 3, 4], n, p=[0.35, 0.3, 0.25, 0.1]),
            "class_id": rng.choice([1, 2, 3, 4, 5], n),
            "confidence": np.round(rng.uniform(0.3, 1.0, n), 4),
            "latency_ms": np.round(rng.gamma(4.0, 6.0, n), 2),
            "weight_g": np.round(rng.uniform(5, 300, n), 1),
        }
    )
    events.loc[[5, 17], "line_id"] = 9  # an unknown line
    events.loc[[8], "class_id"] = 99  # an unknown class
    events.loc[[30, 31], "line_id"] = 1
    events.loc[[30, 31], "latency_ms"] = events["latency_ms"].max() + 1  # a tie on line 1
    checked = rng.random(n) < 0.4
    agree = rng.random(n) < 0.7
    events["checked_class_id"] = pd.array(
        np.where(agree, events["class_id"], rng.choice([1, 2, 3, 4, 5], n)), dtype="Int64"
    )
    events.loc[~checked, "checked_class_id"] = pd.NA
    lines = pd.DataFrame(
        {"line_id": [1, 2, 3, 4], "site": ["Lyon", "Lyon", "Grenoble", "Grenoble"]}
    )
    classes = pd.DataFrame(
        {"class_id": [1, 2, 3, 4, 5], "recyclable": [True, True, False, True, False]}
    )
    return events, lines, classes


def run(kata, name):
    events, lines, classes = make_tables()
    query = getattr(kata("queries"), name)()
    con = duckdb.connect()
    con.register("events", events)
    con.register("lines", lines)
    con.register("classes", classes)
    try:
        result = con.sql(query).df()
    except duckdb.Error as exc:
        pytest.fail(f"{name} : attendu une requête valide, obtenu l'erreur {exc}", pytrace=False)
    return result, (events, lines, classes)


def compare(name, result, expected):
    if list(result.columns) != list(expected.columns):
        pytest.fail(
            f"{name} : attendu les colonnes {list(expected.columns)}, "
            f"obtenu {list(result.columns)}",
            pytrace=False,
        )
    if len(result) != len(expected):
        pytest.fail(f"{name} : attendu {len(expected)} lignes, obtenu {len(result)}", pytrace=False)
    for col in expected.columns:
        got, want = result[col].to_numpy(), expected[col].to_numpy()
        if np.issubdtype(np.asarray(want).dtype, np.number):
            ok = np.allclose(got.astype(float), want.astype(float), atol=1e-9)
        else:
            ok = list(got) == list(want)
        if not ok:
            pytest.fail(
                f"{name}, colonne {col} : attendu {list(want)}, obtenu {list(got)}", pytrace=False
            )


def test_events_per_line(kata):
    result, (events, _, _) = run(kata, "events_per_line")
    expected = (
        events.groupby("line_id")
        .agg(n_events=("event_id", "size"), mean_latency_ms=("latency_ms", "mean"))
        .reset_index()
        .sort_values("line_id")
    )
    expected["mean_latency_ms"] = expected["mean_latency_ms"].round(2)
    compare("events_per_line", result, expected)


def test_confident_classes(kata):
    result, (events, _, _) = run(kata, "confident_classes")
    g = events.groupby("class_id").agg(
        n_events=("event_id", "size"), mean_confidence=("confidence", "mean")
    )
    g = g[g["n_events"] >= 3].reset_index()
    g["mean_confidence"] = g["mean_confidence"].round(3)
    expected = g.sort_values(["mean_confidence", "class_id"], ascending=[False, True]).head(3)
    compare("confident_classes", result, expected)


def test_recyclable_share_per_site(kata):
    result, (events, lines, classes) = run(kata, "recyclable_share_per_site")
    joined = events.merge(lines, on="line_id").merge(classes, on="class_id")
    expected = (
        joined.groupby("site")
        .agg(n_events=("event_id", "size"), recyclable_share=("recyclable", "mean"))
        .reset_index()
        .sort_values("site")
    )
    expected["recyclable_share"] = expected["recyclable_share"].round(3)
    compare("recyclable_share_per_site", result, expected)


def test_operator_agreement(kata):
    result, (events, _, _) = run(kata, "operator_agreement")
    checked = events[events["checked_class_id"].notna()].copy()
    checked["agree"] = (checked["checked_class_id"] == checked["class_id"]).astype(float)
    expected = (
        checked.groupby("class_id")
        .agg(n_checked=("event_id", "size"), agreement=("agree", "mean"))
        .reset_index()
        .sort_values("class_id")
    )
    expected["agreement"] = expected["agreement"].round(3)
    compare("operator_agreement", result, expected)


def test_slowest_per_line(kata):
    result, (events, _, _) = run(kata, "slowest_per_line")
    ordered = events.sort_values(
        ["line_id", "latency_ms", "event_id"], ascending=[True, False, True]
    )
    ordered["rank"] = ordered.groupby("line_id").cumcount() + 1
    expected = ordered[ordered["rank"] <= 2][["line_id", "rank", "event_id", "latency_ms"]]
    compare("slowest_per_line", result, expected)
