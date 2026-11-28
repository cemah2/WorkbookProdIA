# The prediction API, with its model inside (P03 multi-stage build, P06 model baked in).
# Build from the root of the project, after `python -m maintenance.export` wrote model/:
#   docker build -t trivision-maintenance:v2 .

# --- Stage 1: the virtual environment (uv is needed here only) ---
FROM python:3.13-slim AS builder
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy
COPY pyproject.toml uv.lock ./
# --no-default-groups: neither the dev tools nor the training libraries (MLflow, pandera)
RUN uv sync --locked --no-default-groups --no-install-project
COPY README.md ./
COPY src ./src
RUN uv sync --locked --no-default-groups --no-editable

# --- Stage 2: the image we ship ---
FROM python:3.13-slim
# pip is useless at run time, and the copies of urllib3 and msgpack it carries are what Trivy
# flags in the base image: remove it.
RUN python -m pip uninstall --yes --quiet pip \
    && useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin api
COPY --from=builder /app/.venv /app/.venv
COPY model /app/model
ENV PATH="/app/.venv/bin:$PATH" MODEL_DIR=/app/model WEB_CONCURRENCY=1
USER api
EXPOSE 8000
CMD ["uvicorn", "maintenance.api:app", "--host", "0.0.0.0", "--port", "8000"]
