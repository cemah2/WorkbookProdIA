# P03.7 · The image of the wordstore service (reference).
# Build it from the wordstore folder:  docker build -f <this file> -t wordstore:0.1.0 .

# 1. A small official base image, with an exact tag (never latest).
FROM python:3.13-slim

# 2. uv, copied from its official image at a fixed version (no installer to download).
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv

# 3. All the following paths are relative to /app.
WORKDIR /app

# 4. Compile the .pyc files at build time (faster start-up); copy instead of hard links.
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

# 5. The dependencies first: this layer is rebuilt only when pyproject.toml or uv.lock change.
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev

# 6. The code last: changing app.py rebuilds only from here.
COPY app.py ./

# 7. The virtual environment comes first in PATH: `python` is the one of .venv.
ENV PATH="/app/.venv/bin:$PATH"

# 8. A user without privileges (a fixed UID, so that file permissions are predictable).
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin app
USER app

# 9. Documentation: the service listens on port 8000 (publishing is decided by `docker run -p`).
EXPOSE 8000

# 10. Exec form: python is PID 1 and receives the SIGTERM of `docker stop`.
CMD ["python", "app.py"]
