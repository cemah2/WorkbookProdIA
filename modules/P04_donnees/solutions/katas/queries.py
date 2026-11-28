"""P04 · SQL queries on the TriVision tables (P04.7, reference).

See the stub (katas/queries.py) for the description of the tables.
"""


def events_per_line() -> str:
    """Number of events and mean latency of each line."""
    return """
        SELECT line_id,
               COUNT(*) AS n_events,
               ROUND(AVG(latency_ms), 2) AS mean_latency_ms
        FROM events
        GROUP BY line_id
        ORDER BY line_id
    """


def confident_classes() -> str:
    """The 3 classes with the highest mean confidence, among those seen at least 3 times."""
    return """
        SELECT class_id,
               COUNT(*) AS n_events,
               ROUND(AVG(confidence), 3) AS mean_confidence
        FROM events
        GROUP BY class_id
        HAVING COUNT(*) >= 3          -- filters groups (WHERE filters rows)
        ORDER BY mean_confidence DESC, class_id
        LIMIT 3
    """


def recyclable_share_per_site() -> str:
    """For each site, the share of the sorted objects that are recyclable."""
    return """
        SELECT l.site,
               COUNT(*) AS n_events,
               ROUND(AVG(CASE WHEN c.recyclable THEN 1.0 ELSE 0.0 END), 3) AS recyclable_share
        FROM events AS e
        JOIN lines AS l ON l.line_id = e.line_id       -- inner joins drop the unknown
        JOIN classes AS c ON c.class_id = e.class_id   -- lines and classes
        GROUP BY l.site
        ORDER BY l.site
    """


def operator_agreement() -> str:
    """For each predicted class, how often the operator agreed, among the checked events."""
    return """
        SELECT class_id,
               COUNT(*) AS n_checked,
               ROUND(AVG(CASE WHEN checked_class_id = class_id THEN 1.0 ELSE 0.0 END), 3)
                   AS agreement
        FROM events
        WHERE checked_class_id IS NOT NULL   -- never "= NULL": that is never true
        GROUP BY class_id
        ORDER BY class_id
    """


def slowest_per_line() -> str:
    """For each line, its 2 slowest events (a window function)."""
    return """
        WITH ranked AS (
            SELECT line_id,
                   ROW_NUMBER() OVER (
                       PARTITION BY line_id
                       ORDER BY latency_ms DESC, event_id
                   ) AS rank,
                   event_id,
                   latency_ms
            FROM events
        )
        SELECT line_id, rank, event_id, latency_ms
        FROM ranked
        WHERE rank <= 2
        ORDER BY line_id, rank
    """
