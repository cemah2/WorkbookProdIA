# P05 lab, step B: the image of the MLflow tracking server.
# MLflow 3.18 with the PostgreSQL driver (psycopg, as in P04: SQLAlchemy 2.1 uses it for
# postgresql:// addresses) and the S3 client (boto3). The official image
# ghcr.io/mlflow/mlflow:v3.18.0 has neither, and its "-full" variant weighs 2 GB.
FROM python:3.13-slim
# uv (P02) copied from its official image, as in P03
COPY --from=ghcr.io/astral-sh/uv:0.13.10 /uv /bin/uv
# --system: install into the image's Python, there is no virtual environment in a container;
# --no-cache: keep no download cache, the image stays smaller
RUN uv pip install --system --no-cache \
        mlflow==3.18.0 "psycopg[binary]==3.3.9" boto3==1.44.13
# An unprivileged user (P03). --create-home: MLflow and boto3 write small files in the home
# directory (unlike textstats in P03, hence no --no-create-home here)
RUN useradd --uid 10001 --create-home --shell /usr/sbin/nologin mlflow
# The following commands and the server run as this user, from its home directory
USER mlflow
WORKDIR /home/mlflow
# Documentation only: the server listens on port 5000 inside the container
EXPOSE 5000
# The storage settings come from environment variables (compose.yaml and .env):
# MLFLOW_BACKEND_STORE_URI, MLFLOW_ARTIFACTS_DESTINATION, MLFLOW_S3_ENDPOINT_URL, AWS_*.
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000"]
