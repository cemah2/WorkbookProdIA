"""P04 lab, part F: load the TriVision log into PostgreSQL with COPY (P04.16).

Usage (on the VM dev, the database of lab/postgres/compose.yaml running):
    python load_pg.py /data/trivision path/to/db_password.txt
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import psycopg

TABLES = """
DROP TABLE IF EXISTS events, lines, classes;
CREATE TABLE lines (
    line_id            integer PRIMARY KEY,
    site               text NOT NULL,
    conveyor_speed_mps real NOT NULL,
    installed_on       date NOT NULL
);
CREATE TABLE classes (
    class_id   integer PRIMARY KEY,
    name       text NOT NULL,
    material   text NOT NULL,
    recyclable boolean NOT NULL
);
-- The raw log, as it arrives: no constraint yet (it contains duplicates and errors).
CREATE TABLE events (
    event_id         bigint,
    ts               timestamptz,
    line_id          integer,
    class_id         integer,
    confidence       double precision,
    latency_ms       double precision,
    weight_g         double precision,
    checked_class_id integer
);
"""


def copy_csv(cur: psycopg.Cursor, table: str, path: Path) -> None:
    """Stream a CSV file into a table with COPY, 1 MiB at a time."""
    with cur.copy(f"COPY {table} FROM STDIN WITH (FORMAT csv, HEADER true)") as copy:
        with path.open("rb") as f:
            while data := f.read(1 << 20):
                copy.write(data)


def main(root: Path, password_file: Path) -> None:
    password = password_file.read_text().strip()
    conninfo = f"host=127.0.0.1 port=5432 dbname=trivision user=trivision password={password}"
    with psycopg.connect(conninfo) as conn, conn.cursor() as cur:
        cur.execute(TABLES)
        for table in ("lines", "classes", "events"):
            start = time.perf_counter()
            copy_csv(cur, table, root / "raw" / f"{table}.csv")
            cur.execute(f"SELECT count(*) FROM {table}")
            n = cur.fetchone()[0]
            print(f"{table:<8} {n:>9,} rows  {time.perf_counter() - start:6.2f} s")
        cur.execute("ANALYZE")  # refresh the statistics used by the query planner
    # leaving the `with` block commits the transaction (or rolls it back on error)


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
