"""Tests of P04.12 (modules/P04_donnees/katas/dtypes.py): lighter dtypes, same values."""

import numpy as np
import pytest


def table(sample_events):
    df = sample_events(n=2000)
    df["site"] = np.where(df["line_id"] <= 2, "Lyon", "Grenoble")  # few distinct values
    df["comment"] = [f"c{i}" for i in range(len(df))]  # all distinct: stays object
    df["recyclable"] = df["class_id"] != 6
    return df


def test_dtypes(kata, sample_events):
    df = table(sample_events)
    out = kata("dtypes").optimize_dtypes(df)
    expected = {
        "event_id": "int16",
        "line_id": "int8",
        "class_id": "int8",
        "confidence": "float32",
        "latency_ms": "float32",
        "site": "category",
        "comment": "object",
        "recyclable": "bool",
    }
    got = {k: str(out[k].dtype) for k in expected}
    wrong = {k: (v, got[k]) for k, v in expected.items() if got[k] != v}
    if wrong:
        pytest.fail(
            "dtypes : attendu ce que donnent les règles, obtenu des écarts (attendu, obtenu) : "
            f"{wrong}",
            pytrace=False,
        )


def test_values_and_memory(kata, sample_events):
    df = table(sample_events)
    before = df.copy()
    out = kata("dtypes").optimize_dtypes(df)
    if not df.equals(before):
        pytest.fail("DataFrame d'entrée : attendu inchangé, obtenu modifié", pytrace=False)
    for col in ["event_id", "line_id", "class_id"]:
        if out[col].tolist() != df[col].tolist():
            pytest.fail(f"valeurs de {col} : attendu identiques, obtenu modifiées", pytrace=False)
    if not np.allclose(out["latency_ms"], df["latency_ms"], rtol=1e-6, equal_nan=True):
        pytest.fail(
            "valeurs de latency_ms : attendu égales à 1e-6 près, obtenu différentes", pytrace=False
        )
    if out["site"].astype(str).tolist() != df["site"].tolist():
        pytest.fail("valeurs de site : attendu les mêmes textes, obtenu différents", pytrace=False)
    ratio = out.memory_usage(deep=True).sum() / df.memory_usage(deep=True).sum()
    if ratio > 0.8:
        pytest.fail(
            f"mémoire : attendu une réduction (au plus 80 % de l'original), obtenu {ratio:.0%}",
            pytrace=False,
        )
