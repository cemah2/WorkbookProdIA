"""Tests of P04.11 (modules/P04_donnees/katas/formats.py): a partitioned Parquet dataset."""

import pandas as pd
import pytest

pytest.importorskip("pyarrow", reason="PyArrow nécessaire (uv pip install -r requirements.txt)")
pq = pytest.importorskip("pyarrow.parquet")


def written(kata, sample_events, tmp_path):
    events = sample_events(n=800, days=4).sample(frac=1.0, random_state=3)  # unsorted rows
    root = tmp_path / "events_by_day"
    kata("formats").write_partitioned(events, root)
    return events, root


def test_one_folder_per_day(kata, sample_events, tmp_path):
    events, root = written(kata, sample_events, tmp_path)
    folders = sorted(p.name for p in root.iterdir() if p.is_dir()) if root.exists() else []
    expected = sorted(f"day={d}" for d in events["ts"].dt.strftime("%Y-%m-%d").unique())
    if folders != expected:
        pytest.fail(f"dossiers : attendu {expected}, obtenu {folders}", pytrace=False)
    files = list(root.rglob("*.parquet"))
    codecs = {pq.ParquetFile(f).metadata.row_group(0).column(0).compression for f in files}
    if codecs != {"ZSTD"}:
        pytest.fail(f"compression : attendu ZSTD, obtenu {sorted(codecs)}", pytrace=False)


def test_read_one_day(kata, sample_events, tmp_path):
    events, root = written(kata, sample_events, tmp_path)
    day = "2026-03-03"
    columns = ["event_id", "latency_ms"]
    result = kata("formats").read_day(root, day, columns)
    same_day = events[events["ts"].dt.strftime("%Y-%m-%d") == day]
    expected = same_day.sort_values("event_id")[columns].reset_index(drop=True)
    if list(result.columns) != columns:
        pytest.fail(f"colonnes : attendu {columns}, obtenu {list(result.columns)}", pytrace=False)
    if sorted(result["event_id"]) != expected["event_id"].tolist():
        pytest.fail(
            f"lignes du {day} : attendu {len(expected)} événements "
            f"(ids {expected['event_id'].tolist()[:4]}…), "
            f"obtenu {len(result)} (ids {sorted(result['event_id'])[:4]}…)",
            pytrace=False,
        )
    if result["event_id"].tolist() != expected["event_id"].tolist():
        pytest.fail(
            f"ordre des lignes : attendu trié par event_id ({expected['event_id'].tolist()[:4]}…), "
            f"obtenu {result['event_id'].tolist()[:4]}…",
            pytrace=False,
        )
    if not result.index.equals(pd.RangeIndex(len(result))):
        pytest.fail(
            f"index : attendu 0, 1, 2… (un index par défaut), obtenu {result.index[:4].tolist()}…",
            pytrace=False,
        )


def test_other_days_are_not_opened(kata, sample_events, tmp_path):
    """Damage the files of another day: reading 2026-03-03 must not even notice."""
    _, root = written(kata, sample_events, tmp_path)
    for f in (root / "day=2026-03-05").glob("*.parquet"):
        f.write_bytes(b"not a parquet file")
    try:
        kata("formats").read_day(root, "2026-03-03", ["event_id"])
    except Exception as exc:  # noqa: BLE001 (any error means another day was read)
        pytest.fail(
            f"lecture du 2026-03-03 : attendu que les autres jours ne soient pas ouverts, obtenu "
            f"{type(exc).__name__} sur un fichier du 2026-03-05",
            pytrace=False,
        )
