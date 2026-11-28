# P06 lab, step D: the image of the digits API of TriVision, with its model inside.
# Build from mon_travail/P06_servir (the parent folder, which holds katas/ and lab/):
#   docker build -f lab/Dockerfile -t trivision-api:digits-v<N> .
FROM python:3.13-slim
WORKDIR /app
# 1. The dependencies first: this layer is rebuilt only when requirements-api.txt changes
#    (P03). requirements-api.txt pins every package, dependencies of dependencies included.
#    --mount=from=...: uv is borrowed from its official image for this command only, and
#    does not stay in the final image (the same effect as a multi-stage build, P03).
COPY lab/requirements-api.txt .
RUN --mount=from=ghcr.io/astral-sh/uv:0.13.10,source=/uv,target=/bin/uv \
    uv pip install --system --no-cache -r requirements-api.txt
# 2. An unprivileged user (P03): the API needs no right on the system.
RUN useradd --uid 10001 --no-create-home --shell /usr/sbin/nologin api
# 3. The code: your two katas and the two files of the lab.
COPY katas/predict_api.py katas/startup.py lab/model_loader.py lab/serve.py ./
# 4. The model exported at step B (MLmodel, model.skops, version.json...): the image is
#    tied to ONE version of the model, written in its tag.
COPY lab/model/ ./model/
USER api
EXPOSE 8000
# WEB_CONCURRENCY: the number of uvicorn worker processes (overridden in compose.yaml).
ENV MODEL_DIR=/app/model WEB_CONCURRENCY=1
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
