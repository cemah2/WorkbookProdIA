"""P04 lab, part E: validate the TriVision log with the schema of kata P04.9.

Usage (from the lab folder of the module):
    python validate.py /data/trivision
The schema is imported from ../katas/schema.py (your kata).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import pandera.errors

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "katas"))
from schema import events_schema  # noqa: E402 (import after the path is set)


def main(root: Path) -> None:
    events = pd.read_parquet(root / "events.parquet")
    try:
        events_schema().validate(events, lazy=True)  # lazy: collect ALL failures
        print("valid")
    except pandera.errors.SchemaErrors as exc:
        cases = exc.failure_cases  # one row per failing value
        summary = cases.groupby(["column", "check"], dropna=False).size().rename("n_failures")
        print(summary.to_string())
        bad_rows = cases["index"].dropna().unique()
        print(f"{len(bad_rows)} invalid rows out of {len(events):,}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "/data/trivision"))
