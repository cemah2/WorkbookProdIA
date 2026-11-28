"""Tests of P04.9 (modules/P04_donnees/katas/schema.py): a pandera schema.

A valid table must pass; each kind of corruption must be refused, by a rule on the right
column (not because a rule crashed)."""

import numpy as np
import pandas as pd
import pytest

pa = pytest.importorskip(
    "pandera.pandas", reason="pandera nécessaire (uv pip install -r requirements.txt)"
)
errors = pytest.importorskip("pandera.errors")


def schema_of(kata):
    schema = kata("schema").events_schema()
    if not isinstance(schema, pa.DataFrameSchema):
        pytest.fail(
            f"events_schema : attendu un pa.DataFrameSchema, obtenu {type(schema).__name__}",
            pytrace=False,
        )
    return schema


def failures(schema, df):
    """The failure cases of a lazy validation (an empty DataFrame if df is accepted)."""
    try:
        schema.validate(df, lazy=True)
    except errors.SchemaErrors as exc:
        return exc.failure_cases
    return pd.DataFrame(columns=["column", "check", "failure_case"])


def crashed_checks(cases):
    """The rules that raised an error instead of answering (a wrong comparison, for example)."""
    text = cases["failure_case"].astype(str)
    return cases[text.str.contains(r"Error\(", regex=True)]


def describe(cases, n=3):
    rows = cases[["column", "check", "failure_case"]].drop_duplicates(["column", "check"]).head(n)
    return [
        f"{r.column} / {r.check} / {str(r.failure_case)[:100]}"
        for r in rows.itertuples(index=False)
    ]


def test_valid_events_pass(kata, sample_events):
    schema = schema_of(kata)
    cases = failures(schema, sample_events())
    if len(cases):
        crashed = crashed_checks(cases)
        reason = " (une règle a planté au lieu de répondre)" if len(crashed) else ""
        pytest.fail(
            "table valide (poids manquants compris) : attendu acceptée, obtenu refusée"
            f"{reason} : {describe(crashed if len(crashed) else cases)}",
            pytrace=False,
        )


# id -> (description, corruption, column expected in failure_cases or the extra column name)
CORRUPTIONS = {
    "event_id-double": (
        "un event_id en double",
        lambda df: pd.concat([df, df.iloc[[10]]], ignore_index=True),
        "event_id",
    ),
    "date-2099": (
        "une date en 2099",
        lambda df: df.assign(
            ts=df["ts"].where(df.index != 5, pd.Timestamp("2099-01-01", tz="UTC"))
        ),
        "ts",
    ),
    "ligne-inconnue": (
        "une ligne inconnue (9)",
        lambda df: df.assign(line_id=df["line_id"].where(df.index != 5, 9)),
        "line_id",
    ),
    "classe-inconnue": (
        "une classe inconnue (0)",
        lambda df: df.assign(class_id=df["class_id"].where(df.index != 5, 0)),
        "class_id",
    ),
    "confidence-1.7": (
        "une confidence de 1.7",
        lambda df: df.assign(confidence=df["confidence"].where(df.index != 5, 1.7)),
        "confidence",
    ),
    "latence-negative": (
        "une latence négative",
        lambda df: df.assign(latency_ms=df["latency_ms"].where(df.index != 5, -0.5)),
        "latency_ms",
    ),
    "poids-negatif": (
        "un poids négatif",
        lambda df: df.assign(weight_g=df["weight_g"].where(df.index != 5, -3.0)),
        "weight_g",
    ),
    "classe-verifiee-inconnue": (
        "une classe vérifiée inconnue (12)",
        lambda df: df.assign(checked_class_id=df["checked_class_id"].where(df.index != 5, 12.0)),
        "checked_class_id",
    ),
    "confidence-manquante": (
        "une confidence manquante",
        lambda df: df.assign(confidence=df["confidence"].where(df.index != 5, np.nan)),
        "confidence",
    ),
    "colonne-en-trop": (
        "une colonne en trop (operator)",
        lambda df: df.assign(operator="Alice"),
        "operator",
    ),
}


@pytest.mark.parametrize("key", list(CORRUPTIONS))
def test_corruption_is_refused(kata, sample_events, key):
    description, corrupt, column = CORRUPTIONS[key]
    schema = schema_of(kata)
    cases = failures(schema, corrupt(sample_events()))
    if not len(cases):
        pytest.fail(f"table avec {description} : attendu refusée, obtenu acceptée", pytrace=False)
    crashed = crashed_checks(cases)
    if len(crashed):
        pytest.fail(
            f"table avec {description} : attendu un refus par une règle, obtenu une règle qui "
            f"plante : {describe(crashed)}",
            pytrace=False,
        )
    named = (cases["column"].astype(str) == column) | (cases["failure_case"].astype(str) == column)
    if not named.any():
        pytest.fail(
            f"table avec {description} : attendu un refus sur la colonne {column}, obtenu des "
            f"refus ailleurs : {describe(cases)}",
            pytrace=False,
        )
