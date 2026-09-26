# ModelWatch

An ML observability platform. A deliberately simple scikit-learn classifier is
served through a FastAPI service while the platform tracks model versions,
logs every inference, and exposes latency, error and prediction-distribution
metrics. Drift detection, champion/challenger and rollback are on the
[milestone plan](docs/architecture.md#5-milestone-plan).

The infrastructure is the project. The model is Iris.

**Current milestone: M1** — train + register (MLflow), serve (`/predict`,
`/health`, `/model`, `/metrics/summary`), log every inference (SQL), tests,
Docker Compose, CI. See [docs/architecture.md](docs/architecture.md).

## Stack

Python 3.10 · FastAPI · scikit-learn · MLflow (tracking + model registry) ·
SQLAlchemy (SQLite dev / PostgreSQL prod) · Docker Compose · pytest · ruff ·
mypy · GitHub Actions. Prometheus, Grafana and Evidently arrive in M2/M3.

## Quick start (local, no services)

```bash
python -m venv .venv
.venv/Scripts/activate            # Windows      (Linux/macOS: source .venv/bin/activate)
pip install -e ".[dev]"
```

Train and register a model (MLflow uses a local `mlflow.db` by default):

```bash
python -m modelwatch.training.train
```

Serve it:

```bash
uvicorn modelwatch.api.app:app --reload
```

Call it:

```bash
curl -s -X POST http://127.0.0.1:8000/predict -H "content-type: application/json" -d "{\"features\": {\"sepal_length\": 5.1, \"sepal_width\": 3.5, \"petal_length\": 1.4, \"petal_width\": 0.2}}"
```

```bash
curl -s http://127.0.0.1:8000/metrics/summary?window_minutes=60
```

Interactive docs: http://127.0.0.1:8000/docs. MLflow UI: `mlflow ui --backend-store-uri sqlite:///mlflow.db`.

## Quick start (Docker Compose)

```bash
docker compose up -d --build
```

Train inside the API image against the MLflow server:

```bash
docker compose run --rm api python -m modelwatch.training.train
```

Then restart the API so it picks up the new `champion` alias:

```bash
docker compose restart api
```

| Service | URL |
|---|---|
| API | http://localhost:8000 (docs at `/docs`) |
| MLflow | http://localhost:5000 |
| PostgreSQL | `postgresql://modelwatch:modelwatch@localhost:5432/modelwatch` |

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/predict` | Classify one feature vector. Returns prediction, confidence, class probabilities, model version, inference latency and a `request_id`. |
| `GET` | `/health` | 200 when the model is loaded and the log store answers; 503 with a reason otherwise. |
| `GET` | `/model` | Name, version, alias, run id, feature/class names and the training params/metrics of the model being served. |
| `GET` | `/metrics/summary?window_minutes=60` | Inference count, error count/rate, latency p50/p95/p99/mean/max, prediction distribution, mean confidence, versions seen. |

Every request that reaches the model becomes one row in `inference_logs`:
request id, timestamp, model name and version, inference latency, raw input,
input statistics, prediction, confidence, class probabilities, status and
error details.

## Model lifecycle

- `python -m modelwatch.training.train` logs params/metrics/tags and the
  model to MLflow, registers it as `modelwatch-iris-classifier`, and points
  the `champion` alias at the new version. The training frame is logged as
  `baseline/reference.csv` for drift comparison later.
- The API loads `models:/<MODEL_NAME>@<MODEL_ALIAS>` at startup. To roll back,
  re-point the alias in MLflow and restart the API. Set `MODEL_VERSION` to pin
  an explicit version.
- `--seed`, `--C`, `--test-size` and `--max-iter` control training; the same
  arguments produce the same model and metrics.

## Configuration

Environment variables, with defaults in [.env.example](.env.example):
`MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT`, `MODEL_NAME`, `MODEL_ALIAS`,
`MODEL_VERSION`, `DATABASE_URL`, `LOG_LEVEL`.

## Development

```bash
pytest -q
```

```bash
ruff check . && ruff format --check . && mypy src
```

Tests train a real model into a temporary MLflow store and exercise the API
end to end on a temporary SQLite database; nothing touches your local
`mlflow.db` or `modelwatch.db`. CI runs the same commands plus a Docker build.

## Layout

```
src/modelwatch/
  config.py        settings (env-driven)
  schemas.py       typed request/response models
  registry.py      MLflow model resolution + loading
  api/             FastAPI app, dependencies, routes
  db/              SQLAlchemy models + session
  services/        predictor, inference log store, metrics summary
  training/        dataset + reproducible training CLI
tests/             unit + API integration tests
docker/            API image, MLflow server image, Postgres init
docs/              architecture, data flow, milestone plan
```
