# TODO (J4): the image of the API, with the model inside (P03 §4 multi-stage build, P06 §4).
# Build from the root of the project, AFTER `python -m maintenance.export` wrote model/.
#
# Stage 1 "builder", from python:3.13-slim:
#   - copy uv from ghcr.io/astral-sh/uv:0.13.10;
#   - install the dependencies only (pyproject.toml and uv.lock first, for the cache), then
#     the project (README.md and src/), with uv sync --locked --no-editable and
#     --no-default-groups (neither the dev tools nor MLflow and pandera: see pyproject.toml).
# Stage 2, the image you ship, from python:3.13-slim:
#   - a user without privileges (uid 10001);
#   - the virtual environment from the builder, the model folder in /app/model;
#   - PATH, MODEL_DIR=/app/model, WEB_CONCURRENCY=1;
#   - uvicorn serving maintenance.api:app on 0.0.0.0:8000.
# .dockerignore (given) already sends only what is needed.
FROM python:3.13-slim
