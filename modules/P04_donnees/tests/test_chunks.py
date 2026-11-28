"""Tests of P04.10 (modules/P04_donnees/katas/chunks.py): statistics read by chunks."""

import numpy as np
import pandas as pd
import pytest


def write_csv(tmp_path, df):
    path = tmp_path / "events.csv"
    df.to_csv(path, index=False)
    return path


def unbalanced(sample_events):
    """Line 1 only in the first rows, then all lines: the mean of the chunk means is wrong."""
    df = sample_events(n=1000, seed=2)
    df.loc[:299, "line_id"] = 1
    df.loc[:299, "latency_ms"] = 5.0
    return df


def test_exact_statistics(kata, sample_events, tmp_path):
    df = unbalanced(sample_events)
    path = write_csv(tmp_path, df)
    result = kata("chunks").stats_by_line(path, chunksize=200)
    expected = (
        df.groupby("line_id")
        .agg(n_events=("event_id", "size"), mean_latency_ms=("latency_ms", "mean"))
        .reset_index()
    )
    if list(result.columns) != list(expected.columns) or len(result) != len(expected):
        pytest.fail(
            f"résultat : attendu les colonnes {list(expected.columns)} et {len(expected)} lignes, "
            f"obtenu {list(result.columns)} et {len(result)} lignes",
            pytrace=False,
        )
    if (
        result["line_id"].tolist() != expected["line_id"].tolist()
        or result["n_events"].tolist() != expected["n_events"].tolist()
    ):
        pytest.fail(
            f"line_id et n_events : attendu {expected[['line_id', 'n_events']].values.tolist()}, "
            f"obtenu {result[['line_id', 'n_events']].values.tolist()}",
            pytrace=False,
        )
    if not np.allclose(result["mean_latency_ms"], expected["mean_latency_ms"]):
        pytest.fail(
            f"mean_latency_ms : attendu {expected['mean_latency_ms'].round(3).tolist()}, obtenu "
            f"{result['mean_latency_ms'].round(3).tolist()}",
            pytrace=False,
        )


def test_reads_by_chunks_and_only_two_columns(kata, sample_events, tmp_path, monkeypatch):
    path = write_csv(tmp_path, sample_events(n=500))
    calls = []
    original = pd.read_csv

    def spy(*args, **kwargs):
        calls.append(kwargs)
        return original(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", spy)
    kata("chunks").stats_by_line(path, chunksize=123)
    if not calls:
        pytest.fail("lecture : attendu un appel à pd.read_csv, obtenu aucun", pytrace=False)
    kwargs = calls[0]
    if kwargs.get("chunksize") != 123:
        pytest.fail(
            "lecture : attendu chunksize=123 (le paramètre reçu), obtenu "
            f"{kwargs.get('chunksize')}",
            pytrace=False,
        )
    usecols = kwargs.get("usecols")
    if usecols is None or sorted(usecols) != ["latency_ms", "line_id"]:
        pytest.fail(
            f"lecture : attendu usecols avec les deux colonnes utiles, obtenu {usecols}",
            pytrace=False,
        )
