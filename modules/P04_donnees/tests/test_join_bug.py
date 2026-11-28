"""Tests of P04.14 (modules/P04_donnees/katas/join_bug.py): a join that duplicates rows."""

import pandas as pd
import pytest

CLASSES = pd.DataFrame(
    {
        "class_id": [1, 2, 3, 2, 3, 3],
        "name": ["bottle_pet", "can", "carton", "can_alu", "box", "carton"],
        "valid_from": pd.to_datetime(
            ["2024-01-01", "2024-01-01", "2024-01-01", "2025-06-01", "2025-01-01", "2026-02-01"]
        ),
    }
)
CURRENT = {1: "bottle_pet", 2: "can_alu", 3: "carton"}


def joined(kata, sample_events):
    events = sample_events(n=300)
    events["class_id"] = (events["event_id"] % 4).astype("int64")  # 0 is an unknown class
    shuffled = CLASSES.sample(frac=1.0, random_state=0)  # history rows in any order
    out = kata("join_bug").events_with_class_names(events, shuffled)
    return events, out


def test_one_row_per_event(kata, sample_events):
    events, out = joined(kata, sample_events)
    if len(out) != len(events) or out["event_id"].tolist() != events["event_id"].tolist():
        pytest.fail(
            f"lignes : attendu une par événement ({len(events)}, dans l'ordre), obtenu {len(out)}",
            pytrace=False,
        )
    unknown = out.loc[out["class_id"] == 0, "name"]
    if len(unknown) == 0 or unknown.notna().any():
        pytest.fail(
            "classe inconnue (0) : attendu les événements gardés avec un nom manquant, obtenu "
            f"{unknown.head(3).tolist()}",
            pytrace=False,
        )


def test_current_names(kata, sample_events):
    _, out = joined(kata, sample_events)
    known = out[out["class_id"] != 0]
    names = known.groupby("class_id")["name"].agg(lambda s: sorted(set(s))).to_dict()
    expected = {k: [v] for k, v in CURRENT.items()}
    if names != expected:
        pytest.fail(f"noms par classe : attendu {expected}, obtenu {names}", pytrace=False)
