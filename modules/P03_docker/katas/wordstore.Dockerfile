# P03.7 · Write the Dockerfile of the wordstore service, in YOUR copy
# (mon_travail/P03_docker/katas/wordstore.Dockerfile).
#
# The build context is the wordstore folder: pyproject.toml, uv.lock, app.py
# (modules/P03_docker/lab/depart/wordstore, copied to mon_travail/P03_docker/lab/wordstore).
# By hand, from that folder:  docker build -f <this file> -t wordstore:0.1.0 .
#
# Contract:
#   1. the base image is python:3.13-slim (exactly this tag: never "latest");
#   2. uv is copied from the official image ghcr.io/astral-sh/uv at a fixed version (x.y.z);
#   3. the working directory is /app;
#   4. the dependencies are installed from the lock file (`uv sync --locked`), without the
#      development group (--no-dev), BEFORE app.py is copied: a change in app.py must not
#      reinstall them;
#   5. in the container, `python` is the one of the virtual environment of the project:
#      `docker run --rm IMAGE python -c "import psycopg"` works, and pytest is NOT installed;
#   6. the container runs as a user without privileges (not root: its UID is not 0);
#   7. port 8000 is documented with EXPOSE;
#   8. the default command starts the service (python app.py): a CMD (not an ENTRYPOINT,
#      so that `docker run IMAGE python -c ...` replaces it), in exec form (a JSON array).
#
# Test it:  python -m pytest modules/P03_docker/tests/test_wordstore.py -q
