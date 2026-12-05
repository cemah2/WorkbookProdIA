# P12 lab, step D: the image of the TriVision API, with its model inside (as in P06).
# Build from mon_travail/P12_servir_surveiller (the folder that holds katas/ and lab/):
#   docker build -f lab/api/Dockerfile -t trivision-api:v2 .
FROM python:3.13-slim
WORKDIR /app
# 1. The dependencies, pinned with their own dependencies (requirements-api.txt); uv is
#    borrowed from its image for this command only (P06).
COPY lab/api/requirements-api.txt .
RUN --mount=from=ghcr.io/astral-sh/uv:0.13.10,source=/uv,target=/bin/uv \
    uv pip install --system --no-cache -r requirements-api.txt
# 2. An unprivileged user: the API needs no right on the system.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin api
# 3. The code: YOUR three katas, then the API.
COPY katas/metrics.py katas/batching.py katas/drift.py ./katas/
COPY lab/api/app.py lab/api/features.py ./
# 4. The model and the drift reference: the image is tied to ONE version of the model.
COPY lab/api/model/ ./model/
USER api
EXPOSE 8080
# The version is a setting, written in the tag AND given to the process (X-Model-Version).
ARG MODEL_VERSION=v1
ENV TRIVISION_MODEL_VERSION=${MODEL_VERSION}
# --no-access-log: stdout carries only the JSON lines of the API (one per prediction).
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8080", "--no-access-log"]
