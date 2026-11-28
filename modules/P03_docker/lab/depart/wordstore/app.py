"""wordstore: a tiny web service that counts words and keeps the totals in PostgreSQL.

Routes:
    POST /texts       the request body is a UTF-8 text; its words are added to the totals
    GET  /top?n=5     the n most frequent words, as JSON
    GET  /health      200 if the database answers, 503 otherwise

Configuration (environment variables):
    HOST (default 0.0.0.0), PORT (default 8000),
    DB_HOST (default localhost), DB_PORT (default 5432), DB_NAME and DB_USER (default wordstore),
    DB_PASSWORD_FILE (a file that contains the password) or DB_PASSWORD.
"""

from __future__ import annotations

import json
import logging
import os
import re
import signal
import sys
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import psycopg

WORD = re.compile(r"[^\W_]+")  # a run of letters or digits (accents included)
SCHEMA = "CREATE TABLE IF NOT EXISTS words (word TEXT PRIMARY KEY, count BIGINT NOT NULL)"
UPSERT = (
    "INSERT INTO words (word, count) VALUES (%s, %s) "
    "ON CONFLICT (word) DO UPDATE SET count = words.count + EXCLUDED.count"
)

log = logging.getLogger("wordstore")


def db_settings(env: dict[str, str] | None = None) -> dict[str, str | int]:
    """Connection settings read from the environment (the password from a file if given)."""
    env = dict(os.environ) if env is None else env
    password_file = env.get("DB_PASSWORD_FILE")
    if password_file:
        password = Path(password_file).read_text(encoding="utf-8").strip()
    else:
        password = env.get("DB_PASSWORD", "")
    return {
        "host": env.get("DB_HOST", "localhost"),
        "port": int(env.get("DB_PORT", "5432")),
        "dbname": env.get("DB_NAME", "wordstore"),
        "user": env.get("DB_USER", "wordstore"),
        "password": password,
    }


def connect() -> psycopg.Connection:
    return psycopg.connect(**db_settings(), connect_timeout=3)


def init_db() -> None:
    with connect() as conn:
        conn.execute(SCHEMA)


def add_text(text: str) -> int:
    """Add the words of ``text`` to the totals; return the number of words read."""
    counts = Counter(WORD.findall(text.lower()))
    with connect() as conn:
        conn.cursor().executemany(UPSERT, list(counts.items()))
    return sum(counts.values())


def top(n: int) -> list[dict[str, str | int]]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT word, count FROM words ORDER BY count DESC, word LIMIT %s", (n,)
        ).fetchall()
    return [{"word": word, "count": count} for word, count in rows]


class Handler(BaseHTTPRequestHandler):
    def _send(self, status: int, payload: object) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        url = urlparse(self.path)
        if url.path == "/health":
            try:
                with connect() as conn:
                    conn.execute("SELECT 1")
            except psycopg.OperationalError as exc:
                log.warning("health check failed: %s", exc)
                self._send(503, {"status": "database unreachable"})
            else:
                self._send(200, {"status": "ok"})
        elif url.path == "/top":
            n = int(parse_qs(url.query).get("n", ["5"])[0])
            self._send(200, top(n))
        else:
            self._send(404, {"error": "not found"})

    def do_POST(self) -> None:
        if urlparse(self.path).path != "/texts":
            self._send(404, {"error": "not found"})
            return
        length = int(self.headers.get("Content-Length", "0"))
        text = self.rfile.read(length).decode("utf-8")
        self._send(201, {"words": add_text(text)})

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002 (stdlib name)
        log.info("%s %s", self.address_string(), format % args)


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        stream=sys.stderr,
    )
    try:
        init_db()
    except psycopg.OperationalError as exc:
        log.error("cannot reach the database: %s", exc)
        return 1
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    server = ThreadingHTTPServer((host, port), Handler)

    def stop(signum: int, frame: object) -> None:
        # `docker stop` sends SIGTERM: stop cleanly instead of waiting to be killed.
        log.info("received signal %d, shutting down", signum)
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, stop)
    log.info("listening on %s:%d", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
