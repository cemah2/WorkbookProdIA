"""P04 · SQL queries on the TriVision tables (P04.7).

Each function returns the TEXT of one SQL query. Write them in YOUR copy
(mon_travail/P04_donnees/katas/queries.py), then run:

    python -m pytest modules/P04_donnees/tests/test_queries.py -q

The tests run your queries with DuckDB on small tables, and compare the result with the
expected one. The tables (P04 §1 describes them):

    events(event_id, ts, line_id, class_id, confidence, latency_ms, weight_g, checked_class_id)
    lines(line_id, site, conveyor_speed_mps, installed_on)
    classes(class_id, name, material, recyclable)

Write SQL for DuckDB: column names exactly as asked, rows in the order asked. (On PostgreSQL,
ROUND(x, 2) needs an exact number: ROUND(x::numeric, 2), see P04 §5.) To try a query by hand,
see the statement of P04.7 in 02_exercices.md.
"""


def events_per_line() -> str:
    """Number of events and mean latency of each line.

    Columns: line_id, n_events, mean_latency_ms (rounded to 2 decimals with ROUND).
    One row per line_id present in events (even an unknown one), ordered by line_id.
    """
    raise NotImplementedError("P04.7")


def confident_classes() -> str:
    """The 3 classes with the highest mean confidence, among the classes seen at least 3 times.

    Columns: class_id, n_events, mean_confidence (rounded to 3 decimals).
    Ordered by mean_confidence, highest first (ties: by class_id). At most 3 rows.
    """
    raise NotImplementedError("P04.7")


def recyclable_share_per_site() -> str:
    """For each site, the share of the sorted objects that are recyclable.

    Join events with lines (to get the site) and with classes (to get recyclable).
    Events whose line or class is unknown are left out (they have no site or no class).
    Columns: site, n_events, recyclable_share (between 0 and 1, rounded to 3 decimals).
    Ordered by site.
    """
    raise NotImplementedError("P04.7")


def operator_agreement() -> str:
    """For each predicted class, how often the operator agreed, among the CHECKED events.

    An event is checked when checked_class_id is not NULL; the operator agrees when
    checked_class_id = class_id.
    Columns: class_id, n_checked, agreement (share of agreements, rounded to 3 decimals).
    Only the classes with at least one checked event; ordered by class_id.
    """
    raise NotImplementedError("P04.7")


def slowest_per_line() -> str:
    """For each line, its 2 slowest events (a window function).

    Number the events of each line by decreasing latency (ties: by increasing event_id),
    and keep numbers 1 and 2.
    Columns: line_id, rank, event_id, latency_ms.
    Ordered by line_id, then rank.
    """
    raise NotImplementedError("P04.7")
