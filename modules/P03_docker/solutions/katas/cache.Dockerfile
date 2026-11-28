# P03.10 · The Dockerfile that rebuilt everything, fixed (reference).
#
# Two fixes: the dependencies are installed from pyproject.toml and uv.lock alone, before the
# code is copied; and ARG VERSION is declared after that step, because every RUN that follows
# an ARG sees it as an environment variable: a new value invalidates the cache of those steps.

FROM python:3.13-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev
COPY app.py ./
ENV PATH="/app/.venv/bin:$PATH"
ARG VERSION=0.1.0
ENV APP_VERSION=${VERSION}
CMD ["python", "app.py"]
