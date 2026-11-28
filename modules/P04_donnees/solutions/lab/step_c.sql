-- P04 lab, step C3: the two queries to write (reference). Run from the folder /data/trivision.

-- 1. Share of low-confidence predictions (confidence < 0.6) per class, valid events only.
SELECT c.name,
       count(*) AS n_events,
       round(avg(CASE WHEN e.confidence < 0.6 THEN 1.0 ELSE 0.0 END), 3) AS low_conf_share
FROM 'events.parquet' AS e
JOIN read_csv('raw/classes.csv') AS c USING (class_id)
WHERE e.confidence BETWEEN 0 AND 1 AND e.latency_ms >= 0
GROUP BY c.name
ORDER BY low_conf_share DESC;

-- 2. Missing weights per line: which scale has a problem?
SELECT line_id,
       count(*) AS n_events,
       count(*) FILTER (WHERE weight_g IS NULL) AS n_missing,
       round(100.0 * count(*) FILTER (WHERE weight_g IS NULL) / count(*), 2) AS pct_missing
FROM 'events.parquet'
GROUP BY line_id
ORDER BY line_id;
