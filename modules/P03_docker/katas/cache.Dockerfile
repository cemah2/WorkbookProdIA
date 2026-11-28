# P03.10 · This Dockerfile works... but every change rebuilds everything. Fix YOUR copy
# (mon_travail/P03_docker/katas/cache.Dockerfile).
#
# The build context is the wordstore folder (pyproject.toml, uv.lock, app.py).
# The version of the application is given at build time:
#   docker build -f <this file> --build-arg VERSION=0.2.0 -t wordstore:0.2.0 .
#
# Contract:
#   - a change in app.py must NOT reinstall the dependencies: on the next build, the step
#     `RUN uv sync ...` must be CACHED;
#   - a new VERSION must NOT reinstall the dependencies either;
#   - the image keeps everything it does today: the environment variable APP_VERSION holds
#     the value of VERSION, `python` is the one of .venv, the default command is unchanged.
#
# Test it:  python -m pytest modules/P03_docker/tests/test_cache.py -q
# (one test builds the image twice: Docker needed)

FROM python:3.13-slim
ARG VERSION=0.1.0
ENV APP_VERSION=${VERSION}
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv
WORKDIR /app
COPY . .
RUN uv sync --locked --no-dev
ENV PATH="/app/.venv/bin:$PATH"
CMD ["python", "app.py"]
