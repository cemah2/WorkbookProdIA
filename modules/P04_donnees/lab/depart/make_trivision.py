"""Generate the synthetic TriVision sorting log (P04 lab).

TriVision (the common thread of the workbook) sorts objects on conveyor belts. Each time a
camera sees an object, the model predicts its class, and the system logs one event.
This script writes three CSV files:

    lines.csv     the 4 sorting lines (site, conveyor speed)
    classes.csv   the 8 object classes (material, recyclable or not)
    events.csv    one row per sorted object (--rows rows, plus a few re-sent duplicates)

The data are random but reproducible (--seed). Like real logs, they contain defects that a
pipeline must catch: re-sent events (same event_id), impossible confidences, negative
latencies, an unknown line, timestamps in the future. A few weights are missing (legitimate:
the scale of line 4 is sometimes off).

Usage:
    python make_trivision.py --rows 2000000 --out /data/trivision/raw
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.csv as pacsv

LINES = pd.DataFrame(
    {
        "line_id": [1, 2, 3, 4],
        "site": ["Lyon", "Lyon", "Grenoble", "Grenoble"],
        "conveyor_speed_mps": [0.8, 1.0, 1.2, 1.0],
        "installed_on": ["2024-05-13", "2024-05-13", "2025-02-03", "2025-09-22"],
    }
)

CLASSES = pd.DataFrame(
    {
        "class_id": [1, 2, 3, 4, 5, 6, 7, 8],
        "name": [
            "bottle_pet",
            "can_alu",
            "carton",
            "glass_jar",
            "paper",
            "film_pe",
            "tetrapak",
            "other",
        ],
        "material": [
            "plastic",
            "metal",
            "cardboard",
            "glass",
            "paper",
            "plastic",
            "composite",
            "unknown",
        ],
        "recyclable": [True, True, True, True, True, False, True, False],
    }
)

CLASS_PROBS = np.array([0.22, 0.12, 0.18, 0.06, 0.15, 0.10, 0.07, 0.10])
MEAN_WEIGHT_G = np.array([35.0, 15.0, 120.0, 300.0, 60.0, 8.0, 30.0, 50.0])
LINE_PROBS = np.array([0.30, 0.30, 0.25, 0.15])
START = np.datetime64("2026-03-02T00:00:00", "ms")
DAYS = 28


def make_events(rows: int, seed: int) -> pd.DataFrame:
    """The event table, defects included, sorted by time."""
    rng = np.random.default_rng(seed)
    offsets_ms = np.sort(rng.integers(0, DAYS * 24 * 3600 * 1000, size=rows))
    class_id = rng.choice(np.arange(1, 9), size=rows, p=CLASS_PROBS)
    line_id = rng.choice(np.arange(1, 5), size=rows, p=LINE_PROBS)
    confidence = np.round(rng.beta(8, 2, size=rows), 4)
    latency_ms = np.round(rng.gamma(4.0, 6.0, size=rows) + 3.0 * (line_id == 3), 2)
    weight_g = np.round(MEAN_WEIGHT_G[class_id - 1] * rng.lognormal(0.0, 0.25, size=rows), 1)
    checked = rng.random(rows) < 0.05  # 5 % of the objects are checked by an operator
    agrees = rng.random(rows) < 0.9
    other = rng.integers(1, 9, size=rows)
    checked_class_id = np.where(agrees, class_id, other).astype("float64")
    checked_class_id[~checked] = np.nan

    events = pd.DataFrame(
        {
            "event_id": np.arange(1, rows + 1, dtype=np.int64),
            "ts": START + offsets_ms.astype("timedelta64[ms]"),
            "line_id": line_id,
            "class_id": class_id,
            "confidence": confidence,
            "latency_ms": latency_ms,
            "weight_g": weight_g,
            "checked_class_id": checked_class_id,
        }
    )

    # Legitimate missing values: the scale of line 4 is sometimes off.
    scale_off = (events["line_id"] == 4).to_numpy() & (rng.random(rows) < 0.06)
    events.loc[scale_off, "weight_g"] = np.nan

    # Defects that a pipeline must catch (a few per ten thousand rows each).
    def pick(fraction: float) -> np.ndarray:
        return rng.random(rows) < fraction

    events.loc[pick(0.0005), "confidence"] = 1.7
    events.loc[pick(0.0005), "latency_ms"] = -1.0
    events.loc[pick(0.0005), "line_id"] = 9
    future = pick(0.0001)
    events.loc[future, "ts"] = np.datetime64("2099-01-01T00:00:00", "ms")

    # Re-sent events: same event_id and content, logged again 5 ms later.
    resent = events[pick(0.001)].copy()
    resent["ts"] = resent["ts"] + np.timedelta64(5, "ms")
    events = pd.concat([events, resent], ignore_index=True)
    events = events.sort_values(["ts", "event_id"], kind="stable", ignore_index=True)
    events["checked_class_id"] = events["checked_class_id"].astype("Int64")
    return events


def write_csv(df: pd.DataFrame, path: Path) -> None:
    """Write a CSV quickly with PyArrow (timestamps as ISO 8601, in UTC)."""
    table = pa.Table.from_pandas(df, preserve_index=False)
    if "ts" in df.columns:
        ts = pa.compute.strftime(table["ts"], format="%Y-%m-%dT%H:%M:%S.%fZ")
        # %f gives nanoseconds with PyArrow: keep milliseconds (23 characters + Z).
        ts = pa.compute.utf8_slice_codeunits(ts, 0, 23)
        ts = pa.compute.binary_join_element_wise(ts, pa.scalar("Z"), "")
        table = table.set_column(table.schema.get_field_index("ts"), "ts", ts)
    pacsv.write_csv(table, path, pacsv.WriteOptions(quoting_style="none"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate the TriVision sorting log.")
    parser.add_argument("--rows", type=int, default=2_000_000, help="events (default 2000000)")
    parser.add_argument("--seed", type=int, default=2026, help="random seed (default 2026)")
    parser.add_argument("--out", type=Path, default=Path("data/raw"), help="output folder")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(LINES, args.out / "lines.csv")
    write_csv(CLASSES, args.out / "classes.csv")
    events = make_events(args.rows, args.seed)
    write_csv(events, args.out / "events.csv")
    print(f"{len(events)} events written to {args.out / 'events.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
