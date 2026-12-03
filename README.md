# ModelWatch

An ML observability platform. A deliberately simple scikit-learn classifier is
served through a FastAPI service while the platform tracks model versions,
logs every inference, and exposes latency, error and prediction-distribution
metrics, detects input drift, shadow-scores a challenger, measures accuracy
from delayed labels, and rehearses a rollback end to end. All six milestones of
the [plan](docs/architecture.md#5-milestone-plan) are done.

The infrastructure is the project. The model is Iris.

**Current milestone: M6 (final)** — M1 trained, registered (MLflow), served
(`/predict`, `/health`, `/model`, `/metrics/summary`) and logged every
inference to SQL. M2 added Prometheus instrumentation (`/metrics`), Prometheus
and Grafana in Compose with a provisioned dashboard, and a traffic simulator.
M3 added Evidently drift detection against each model version's training
baseline (`/drift`, scheduled HTML reports, drift gauges and dashboard row).
M4 added champion/challenger shadow scoring with agreement reporting and
`POST /model/reload` for promotions and rollbacks without a restart. M5 added
delayed ground truth (`POST /feedback`) so champion and challenger accuracy are
measured on live traffic. M6 adds the rollback rehearsal: a script that
promotes a deliberately degraded model, watches the signals, applies a rollback
policy and restores the previous champion, plus the
[rollback runbook](docs/runbooks/rollback.md).
See [docs/architecture.md](docs/architecture.md).

## Stack

Python 3.10 · FastAPI · scikit-learn · MLflow (tracking + model registry) ·
SQLAlchemy (SQLite dev / PostgreSQL prod) · Evidently · prometheus_client ·
Prometheus · Grafana · Docker Compose · pytest · ruff · mypy · GitHub Actions.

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

Then tell the API to pick up the new `champion` alias (no restart needed):

```bash
curl -s -X POST http://localhost:8000/model/reload
```

| Service | URL |
|---|---|
| API | http://localhost:8000 (docs at `/docs`, Prometheus exposition at `/metrics`) |
| MLflow | http://localhost:5000 |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (anonymous viewer; admin login `admin` / `admin`) |
| PostgreSQL | `postgresql://modelwatch:modelwatch@localhost:5432/modelwatch` |

Host ports are overridable when another stack already holds one: put
`API_PORT=8001`, `POSTGRES_PORT=5433` (also `MLFLOW_PORT`, `PROMETHEUS_PORT`,
`GRAFANA_PORT`) in a `.env` next to `docker-compose.yml`. The MLflow server
runs with one worker and an explicit `--allowed-hosts` list: four workers do
not fit in a small Docker Desktop VM, and MLflow 3 rejects the in-network
`mlflow:5000` Host header otherwise.

The Grafana dashboard **ModelWatch - Model Overview** is provisioned
automatically. Give it something to show:

```bash
docker compose run --rm api python -m modelwatch.tools.simulate_traffic --url http://api:8000 --rate 5 --duration 300
```

## API

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/predict` | Classify one feature vector. Returns prediction, confidence, class probabilities, model version, inference latency and a `request_id`. |
| `GET` | `/health` | 200 when the model is loaded and the log store answers; 503 with a reason otherwise. |
| `GET` | `/model` | Name, version, alias, run id, feature/class names and the training params/metrics of the model being served, plus the challenger version if one is loaded. |
| `POST` | `/model/reload` | Re-resolve the champion and challenger aliases from MLflow and swap them in without a restart. Returns what changed. |
| `POST` | `/feedback` | Attach the true label to an earlier `request_id`. Grades the champion's prediction and the challenger's shadow prediction; relabelling overwrites. |
| `GET` | `/metrics` | Prometheus exposition (see below). |
| `GET` | `/drift?window_minutes=60` | Per-feature drift of recent inputs vs the served model's training baseline (Evidently, KS test). Status `ok`, `drift_detected`, `insufficient_data` or `no_baseline`. |
| `GET` | `/drift/report` | Latest Evidently HTML report written by the scheduled drift job. |
| `GET` | `/metrics/summary?window_minutes=60&model_version=` | Inference count, error count/rate, latency p50/p95/p99/mean/max, prediction distribution, mean confidence, versions seen, challenger agreement and, once labels arrive, accuracy (overall, per class, challenger), computed from the inference log. |

Every request that reaches the model becomes one row in `inference_logs`:
request id, timestamp, model name and version, inference latency, raw input,
input statistics, prediction, confidence, class probabilities, status and
error details, the challenger's shadow prediction, and (after feedback) the
actual label and whether each model was right.

## Metrics and dashboard

`GET /metrics` exposes, per model version:

| Metric | What it tracks |
|---|---|
| `modelwatch_inference_requests_total{status}` | inference count by outcome (`ok`, `invalid_input`, `error`) |
| `modelwatch_inference_latency_seconds` | model-only latency histogram |
| `modelwatch_predictions_total{prediction}` | prediction distribution |
| `modelwatch_prediction_confidence` | confidence histogram |
| `modelwatch_input_feature_value{feature}` | input distribution per feature |
| `modelwatch_http_request_duration_seconds{method,path,status_code}` | HTTP latency and status mix by route |
| `modelwatch_model_info{model_version,alias,run_id}` / `modelwatch_model_loaded` | served version and readiness |
| `modelwatch_inference_log_writes_total{result}` | inference log write health |

Generate traffic locally (noisy Iris rows, a share of malformed requests, an
optional drift shift on the petal features):

```bash
python -m modelwatch.tools.simulate_traffic --url http://127.0.0.1:8000 --rate 5 --duration 60 --invalid-rate 0.05
```

```bash
python -m modelwatch.tools.simulate_traffic --drift 1.5 --duration 120
```

## Champion / challenger

Register a second version under the `challenger` alias and the API shadow-scores
every request with it. The client only ever sees the champion; the inference
log records both predictions and whether they agreed, the summary gains a
`challenger` block (agreement rate, latency, distribution), and the dashboard
shows agreement over time plus champion vs challenger latency.

```bash
python -m modelwatch.training.train --C 0.05 --alias challenger
```

```bash
curl -s -X POST http://127.0.0.1:8000/model/reload
```

Promotion is an alias change followed by a reload. Point `champion` at the
challenger's version in the MLflow UI (or with `MlflowClient.set_registered_model_alias`)
and call `/model/reload`; the old champion is gone from the response, and the
challenger slot empties until a new challenger is aliased.

## Model performance (delayed labels)

Ground truth usually arrives after the prediction. Post it against the
`request_id` and the row is graded in place:

```bash
curl -s -X POST http://127.0.0.1:8000/feedback -H 'content-type: application/json' -d '{"request_id": "<id from /predict>", "actual": "setosa"}'
```

The summary gains a `performance` block (labelled count, accuracy, per-class
accuracy, challenger accuracy on the same requests), Prometheus gains
`modelwatch_feedback_total{outcome}` and `modelwatch_challenger_feedback_total{outcome}`,
and the dashboard's performance row shows rolling champion vs challenger
accuracy. The simulator knows the true species of every row it sends and posts
it by default; `--feedback-rate 0.3` labels only a sample, `--feedback-rate 0`
none.

## Drift detection

Each training run logs its training frame as `baseline/reference.csv`. The API
downloads the served version's baseline at startup and compares it with the
inputs of recent successful predictions using Evidently (Kolmogorov-Smirnov per
feature, p-value threshold 0.05; dataset drift when at least half the features
drift). Three ways to run it, all sharing one service:

- `GET /drift` computes on demand and returns a typed report.
- A scheduled in-process job runs every `DRIFT_INTERVAL_SECONDS` (default 300),
  updates the `modelwatch_drift_*` Prometheus gauges and writes the Evidently
  HTML report, served at `GET /drift/report`.
- `python -m modelwatch.tools.drift_report --html` for cron or CI; exits 2 when
  drift is detected.

Rehearse it: run the simulator with `--drift 1.5` for a couple of minutes, then
open `/drift` or the dashboard's drift row. The petal features drift, the sepal
features do not.

## Model lifecycle

- `python -m modelwatch.training.train` logs params/metrics/tags and the
  model to MLflow, registers it as `modelwatch-iris-classifier`, and points
  the `champion` alias at the new version. The training frame is logged as
  `baseline/reference.csv` for drift comparison later.
- The API loads `models:/<MODEL_NAME>@<MODEL_ALIAS>` at startup. To roll back,
  re-point the alias in MLflow and `POST /model/reload`. Set `MODEL_VERSION` to
  pin an explicit version.
- `--seed`, `--C`, `--test-size` and `--max-iter` control training; the same
  arguments produce the same model and metrics. `--label-noise 0.8` shifts a
  seeded share of training labels to produce a knowingly bad model for
  rollback rehearsals.

## Rollback rehearsal

The [runbook](docs/runbooks/rollback.md) is what an operator does by hand. The
simulation does the same steps against a running API and leaves everything as
it found it:

```bash
python -m modelwatch.tools.rollback_simulation --url http://127.0.0.1:8000 --duration 60 --report reports/rollback.json
```

It records the champion, trains and registers a degraded model, promotes it
(alias + reload), sends labelled traffic, reads that version's own
`/metrics/summary` and `/drift`, applies the policy (accuracy below 0.85 over
at least 20 labels, mean confidence below 0.6, error rate above 0.5, or
dataset drift), then re-points the alias and reloads. Exit code 0 means the
policy caught the degradation; 1 means it missed it. Watch the "Served version"
and "Rolling accuracy" panels while it runs.

## Configuration

Environment variables, with defaults in [.env.example](.env.example):
`MLFLOW_TRACKING_URI`, `MLFLOW_EXPERIMENT`, `MODEL_NAME`, `MODEL_ALIAS`,
`MODEL_VERSION`, `CHALLENGER_ALIAS`, `SHADOW_ENABLED`, `DATABASE_URL`,
`DRIFT_WINDOW_MINUTES`, `DRIFT_MIN_ROWS`, `DRIFT_INTERVAL_SECONDS`,
`DRIFT_REPORT_DIR`, `LOG_LEVEL`.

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
  services/        predictor, inference log store, Prometheus metrics, drift, summary
  tools/           traffic simulator, drift report CLI, rollback simulation
  training/        dataset + reproducible training CLI
tests/             unit + API integration tests
docker/            API image, MLflow server image, Postgres init, Prometheus config, Grafana provisioning
docs/              architecture, data flow, milestone plan, runbooks
```
