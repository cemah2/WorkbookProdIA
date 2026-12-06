# TODO (J4): the image of the API, with ONE version of the model inside (P03 §4 multi-stage
# build, P06 §4, PJ1). Build from the root of the repository, after model/ holds the three
# files of a version (model.onnx, reference.npz, manifest.json): the release workflow
# (.github/workflows/release.yml) prepares it, and you can do the same by hand on dev.
#   docker build --build-arg VERSION=v1 -t trivision-serve:v1 .
#
# Stage 1 "builder", from python:3.13-slim:
#   - copy uv from ghcr.io/astral-sh/uv:0.13.10;
#   - install the dependencies only (pyproject.toml and uv.lock first, for the cache), then
#     the project (README.md and src/), with uv sync --locked --no-editable and
#     --no-default-groups (neither PyTorch nor the dev tools: see pyproject.toml).
# Stage 2, the image you ship, from python:3.13-slim:
#   - remove pip (useless at run time; Trivy flags the copies of libraries it carries, PJ1);
#   - a user without privileges (uid 10001), the one that runs the API;
#   - the virtual environment from the builder, and model/ in /app/model;
#   - three build arguments VERSION, REVISION (the git commit) and SOURCE (the URL of your
#     repository), written as labels org.opencontainers.image.version, .revision, .source
#     (GHCR links the package to the repository named by .source);
#   - ENV: PATH (the virtual environment first), TRIVISION_MODEL_DIR=/app/model and
#     ORT_DISABLE_TELEMETRY=1 (no usage telemetry from ONNX Runtime in production);
#   - EXPOSE 8080, and uvicorn serving trivision_serve.api:create_app_from_env with
#     --factory, on 0.0.0.0:8080, with --no-access-log (one JSON line per prediction is enough).
# .dockerignore (given) already sends only what is needed.
FROM python:3.13-slim
