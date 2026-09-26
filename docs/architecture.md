# ModelWatch — Architecture

ModelWatch is an ML observability platform. The model is deliberately simple
(a scikit-learn classifier on the Iris dataset); the engineering effort goes
into serving, versioning, inference logging, metrics and drift.

## 1. System overview

```
                         +------------------------------+
                         |        Training job          |
                         |  python -m modelwatch.       |
                         |        training.train        |
                         +------+---------------+-------+
                                | params/metrics| model + baseline
                                v               v
                         +------------------------------+
                         |      MLflow Tracking +       |
                         |      Model Registry          |
                         |  (alias: champion -> v N)    |
                         +--------------+---------------+
                                        | load models:/<name>@champion
                                        v
 client -- POST /predict --------->  +------------------------------+
 client -- GET  /health ---------->  |        ModelWatch API        |
 client -- GET  /model ----------->  |          (FastAPI)           |
 client -- GET  /metrics/summary ->  |                              |
                                     |  Predictor -> InferenceLog   |
                                     +------+---------------+-------+
                                            | rows          | /metrics (M2)
                                            v               v
                                 +----------------+  +----------------+
                                 |  PostgreSQL    |  |  Prometheus    |
                                 | inference_logs |  |      (M2)      |
                                 +-------+--------+  +-------+--------+
                                         |                   |
                                         v                   v
                                 +----------------+  +----------------+
                                 | Evidently drift|  |    Grafana     |
                                 |  reports (M3)  |  |  dashboard (M2)|
                                 +----------------+  +----------------+
```

Two persistence stores, one per concern:

| Store | Owns | Why separate |
|---|---|---|
| MLflow (tracking + registry) | experiments, params, metrics, model artifacts, baseline dataset, model versions and aliases | Model lifecycle is a training-time concern and needs artifact storage. |
| PostgreSQL `inference_logs` | one row per prediction request | Serving-time facts, high write volume, queried for summaries and drift. |

The API never writes to MLflow. Training never touches `inference_logs`.

## 2. Directory structure

```
ModelWatch/
├── docs/
│   └── architecture.md            # this file
├── src/modelwatch/
│   ├── config.py                  # Settings (pydantic-settings), all env-driven
│   ├── schemas.py                 # Typed request/response models (pydantic)
│   ├── registry.py                # Resolve + load a model version from MLflow
│   ├── api/
│   │   ├── app.py                 # FastAPI app factory + lifespan (loads model, inits DB)
│   │   ├── state.py               # AppState: settings, engine, log store, loaded model
│   │   ├── deps.py                # Dependency accessors (predictor, log store, settings)
│   │   └── routes.py              # /predict /health /model /metrics/summary
│   ├── db/
│   │   ├── models.py              # SQLAlchemy ORM: InferenceLog
│   │   └── session.py             # engine/session factory (SQLite dev, Postgres prod)
│   ├── services/
│   │   ├── predictor.py           # input validation, inference, latency, input stats
│   │   ├── inference_log.py       # write/read inference records
│   │   └── summary.py             # aggregate metrics over a time window
│   └── training/
│       ├── data.py                # deterministic dataset loading + split
│       └── train.py               # reproducible training + MLflow logging + registration
├── tests/                         # pytest (unit + API integration on temp MLflow/SQLite)
├── docker/
│   ├── Dockerfile                 # API image
│   ├── mlflow/Dockerfile          # MLflow server with Postgres driver
│   └── postgres/init.sql          # creates the `mlflow` database next to `modelwatch`
├── docker-compose.yml             # postgres + mlflow + api  (prometheus/grafana in M2)
├── .github/workflows/ci.yml       # lint, type-check, tests, docker build
├── pyproject.toml
└── README.md
```

Rules that keep the codebase honest:

- No notebooks. Training is a CLI module with arguments and a fixed seed.
- Every HTTP boundary is a pydantic schema (`schemas.py`). No untyped dicts leak out.
- Every model load goes through `registry.py`; the API never references a file path.
- Every prediction that reaches the model, successful or not, becomes one `InferenceLog` row.

## 3. Data flow

### 3.1 Training flow (`modelwatch.training.train`)

1. `data.load_dataset()` loads Iris, renames features to snake_case, maps the
   integer target to class-name strings, and returns a stratified, seeded split.
2. A `Pipeline(StandardScaler -> LogisticRegression)` is fitted.
3. Under one MLflow run: params (model type, `C`, seed, split sizes), metrics
   (accuracy, macro F1, log loss on the held-out set), tags (dataset name,
   feature names, class names as JSON).
4. The model is logged with an inferred signature and input example, and
   registered as `<model_name>`. The training frame is logged as
   `baseline/reference.csv`. This is the reference distribution for drift (M3).
5. The new version is given the alias `champion` (configurable). Serving
   resolves the alias, so promoting a model is a registry operation, not a
   deploy.

### 3.2 Serving flow (`POST /predict`)

```
request -> pydantic validation (types)        -> 422 on type error (not logged)
        -> Predictor.validate (feature names)  -> InvalidInputError -> 422, LOGGED
        -> DataFrame in feature order
        -> model.predict_proba  (timed: inference latency)
        -> label = argmax, confidence = max proba
        -> input stats (mean/std/min/max of the feature vector)
        -> InferenceLog row  {request_id, timestamp, model_name, model_version,
                              latency_ms, input_features, input_stats,
                              prediction, confidence, probabilities,
                              status, error_message}
        -> PredictResponse
```

Log writes are guarded: a failed write is logged as a warning and never fails
the prediction. Type-level 422s raised by FastAPI before the handler are not
logged, because they never reached the model.

### 3.3 Startup flow

`create_app()` -> lifespan: build engine, create tables, resolve
`models:/<name>@<alias>` in MLflow, load the sklearn pipeline plus its
signature. If the model cannot be loaded the app still starts: `/health`
returns 503 with the reason and `/predict` returns 503. This mirrors a
readiness probe rather than a crash loop.

### 3.4 Summary flow (`GET /metrics/summary?window_minutes=60`)

Reads `inference_logs` in the window and returns inference count, error count
and rate, latency percentiles (p50/p95/p99/mean/max), prediction distribution,
mean confidence and the model versions seen. This is computed from rows on
purpose: it is the ground truth that Prometheus/Grafana (M2) should agree with.

## 4. Configuration

All settings are environment variables (see `.env.example`), read once by
`config.Settings`:

| Variable | Default | Purpose |
|---|---|---|
| `MLFLOW_TRACKING_URI` | `sqlite:///mlflow.db` | Tracking + registry backend |
| `MLFLOW_EXPERIMENT` | `modelwatch` | Experiment name for training runs |
| `MODEL_NAME` | `modelwatch-iris-classifier` | Registered model name |
| `MODEL_ALIAS` | `champion` | Alias the API serves |
| `MODEL_VERSION` | unset | Pin an explicit version instead of the alias |
| `DATABASE_URL` | `sqlite:///modelwatch.db` | Inference log store |

Local dev uses SQLite for both stores so the whole thing runs with no services.
Docker Compose swaps both to PostgreSQL and a real MLflow server by env alone.

## 5. Milestone plan

| # | Milestone | Deliverable | Status |
|---|---|---|---|
| M1 | **Serve + track + log** | Reproducible training -> MLflow registry; API with `/predict`, `/health`, `/model`, `/metrics/summary`; typed schemas; inference logging to SQL; tests; Dockerfile + Compose (postgres, mlflow, api); CI | **done** |
| M2 | Metrics pipeline | `prometheus_client` instrumentation (`/metrics`): request/inference counters by version and status, latency histogram, prediction-class counter, confidence histogram; Prometheus + Grafana services in Compose; provisioned dashboard JSON | next |
| M3 | Drift detection | Evidently data-drift report comparing recent `inference_logs` against `baseline/reference.csv` from the model's run; `GET /drift` and a scheduled report job writing HTML + drift metrics to Prometheus | |
| M4 | Champion / challenger | Load `@champion` and `@challenger`; shadow-score every request with the challenger; log both; compare agreement and latency in the summary | |
| M5 | Rollback simulation | Script that promotes a deliberately degraded model, watches drift/performance signals, and re-points the alias; documented runbook | |
| M6 | Model performance | Delayed-label endpoint (`POST /feedback`) to attach ground truth to a `request_id`; rolling accuracy in summary and Grafana | |

M1 is the smallest slice where every layer exists end to end and can be
exercised by a test. Everything after it adds a consumer of the data M1 already
records.

## 6. Non-goals (for now)

- Async/queued log writes (sync guarded writes are fine at demo volumes).
- Authentication on the API.
- Multi-model routing; one registered model name per deployment.
- GPU / PyTorch. The registry code is framework-agnostic via MLflow flavors,
  so swapping to a PyTorch model later touches only `training/`.
