"""Tests of P04.13 (modules/P04_donnees/katas/clean_pipeline.py): a cleaning step with bugs."""

import pandas as pd
import pytest

NOW = pd.Timestamp("2026-04-01", tz="UTC")


def corrupted(sample_events):
    df = sample_events(n=400)
    resent = df.iloc[[20, 21]].copy()
    resent["ts"] = resent["ts"] + pd.Timedelta(milliseconds=5)  # re-sent, 5 ms later
    df = pd.concat([df, resent], ignore_index=True)
    df.loc[30, "confidence"] = 1.7
    df.loc[31, "confidence"] = -0.2
    df.loc[32, "latency_ms"] = -0.5
    df.loc[33, "line_id"] = 9
    df.loc[34, "ts"] = pd.Timestamp("2099-01-01", tz="UTC")
    return df


def cleaned(kata, sample_events):
    df = corrupted(sample_events)
    before = df.copy()
    out = kata("clean_pipeline").clean_events(df, NOW)
    if not df.equals(before):
        pytest.fail("events : attendu inchangé, obtenu modifié", pytrace=False)
    return df, out


def test_resent_events_kept_once(kata, sample_events):
    _, out = cleaned(kata, sample_events)
    dup = out["event_id"][out["event_id"].duplicated()].tolist()
    if dup:
        pytest.fail(f"event_id en double : attendu aucun, obtenu {dup}", pytrace=False)
    if len(out) != 400 - 5:
        pytest.fail(
            f"nombre d'événements gardés : attendu {400 - 5} (5 événements invalides retirés, les "
            f"poids manquants gardés), obtenu {len(out)}",
            pytrace=False,
        )


def test_impossible_confidences_removed(kata, sample_events):
    _, out = cleaned(kata, sample_events)
    bad = out.loc[~out["confidence"].between(0, 1), "confidence"].tolist()
    if bad:
        pytest.fail(f"confidences hors de [0, 1] : attendu aucune, obtenu {bad}", pytrace=False)


def test_negative_latencies_removed(kata, sample_events):
    _, out = cleaned(kata, sample_events)
    bad = out.loc[out["latency_ms"] < 0, "latency_ms"].tolist()
    if bad:
        pytest.fail(f"latences négatives : attendu aucune, obtenu {bad}", pytrace=False)


def test_first_occurrence_is_kept(kata, sample_events):
    """A re-sent event is kept once: its FIRST occurrence (the smallest ts)."""
    df, out = cleaned(kata, sample_events)
    original = df.iloc[:400].set_index("event_id")["ts"]
    for event_id in (21, 22):
        kept = out.loc[out["event_id"] == event_id, "ts"].tolist()
        if kept != [original[event_id]]:
            pytest.fail(
                f"événement renvoyé {event_id} : attendu la première occurrence "
                f"(ts = {original[event_id]}), obtenu {kept}",
                pytrace=False,
            )
