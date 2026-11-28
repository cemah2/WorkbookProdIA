# wordstore

A tiny web service that counts words and keeps the totals in PostgreSQL (P03 lab).

- `POST /texts`: the request body is a UTF-8 text; its words are added to the totals.
- `GET /top?n=5`: the most frequent words, as JSON.
- `GET /health`: 200 if the database answers, 503 otherwise.

Configuration by environment variables: see the docstring of `app.py`.
