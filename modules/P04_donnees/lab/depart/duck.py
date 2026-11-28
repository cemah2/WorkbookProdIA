"""P04 lab, part C: SQL directly on the files, with DuckDB.

Usage:
    python duck.py /data/trivision
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import duckdb

QUERY = """
SELECT line_id, count(*) AS n_events, round(avg(latency_ms), 2) AS mean_latency_ms
FROM {source}
WHERE confidence BETWEEN 0 AND 1 AND latency_ms >= 0
GROUP BY line_id
ORDER BY line_id
"""


def main(root: Path) -> None:
    con = duckdb.connect()  # in memory: nothing is written on disk
    sources = {
        "CSV": f"read_csv('{root}/raw/events.csv')",
        "Parquet": f"'{root}/events.parquet'",
    }
    for name, source in sources.items():
        for _ in range(2):  # the second run shows the time once the file is in the OS cache
            start = time.perf_counter()
            result = con.sql(QUERY.format(source=source)).fetchall()
            elapsed = time.perf_counter() - start
        print(f"{name:<8} {elapsed:.3f} s  {result}")

    # A join with the small tables, and the result as a pandas DataFrame
    report = con.sql(f"""
        SELECT l.site, c.name, count(*) AS n
        FROM '{root}/events.parquet' AS e
        JOIN read_csv('{root}/raw/lines.csv') AS l USING (line_id)
        JOIN read_csv('{root}/raw/classes.csv') AS c USING (class_id)
        GROUP BY ALL
        ORDER BY n DESC
        LIMIT 5
    """).df()
    print(report)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "/data/trivision"))
