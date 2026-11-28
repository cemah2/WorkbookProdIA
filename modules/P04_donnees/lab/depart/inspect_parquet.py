"""P04 lab, part B: what is inside a Parquet file (metadata, per-column sizes, statistics).

Usage:
    python inspect_parquet.py /data/trivision/events.parquet
"""

from __future__ import annotations

import sys

import pyarrow.parquet as pq


def main(path: str) -> None:
    meta = pq.ParquetFile(path).metadata  # read from the footer: no data is decoded
    print(
        f"rows: {meta.num_rows:,}   row groups: {meta.num_row_groups}   columns: {meta.num_columns}"
    )
    print(f"{'column':<18}{'stored':>10}{'encoded':>11}  min .. max (row group 0)")
    for j in range(meta.num_columns):
        chunks = [meta.row_group(i).column(j) for i in range(meta.num_row_groups)]
        stored = sum(c.total_compressed_size for c in chunks) / 2**20  # on disk, after zstd
        encoded = sum(c.total_uncompressed_size for c in chunks) / 2**20  # before zstd
        stats = chunks[0].statistics
        span = f"{stats.min} .. {stats.max}" if stats is not None and stats.has_min_max else "-"
        print(f"{chunks[0].path_in_schema:<18}{stored:>6.1f} MiB{encoded:>7.1f} MiB  {span}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/data/trivision/events.parquet")
