FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# MLflow server with a PostgreSQL driver for the backend store.
# The version is pinned to match the client in pyproject.toml.
ARG MLFLOW_VERSION
RUN pip install --upgrade pip \
    && pip install "mlflow==${MLFLOW_VERSION}" "psycopg2-binary>=2.9"

EXPOSE 5000

# Backend store and artifact destination come from docker-compose.
CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000"]
