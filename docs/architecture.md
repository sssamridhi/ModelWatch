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
                                            | rows          | GET /metrics (scraped every 5s)
                                            v               v
                                 +----------------+  +----------------+
                                 |  PostgreSQL    |  |  Prometheus    |
                                 | inference_logs |  |  time series   |
                                 +-------+--------+  +-------+--------+
                                         |                   |
                                         v                   v
                                 +----------------+  +----------------+
                                 | Evidently drift|  |    Grafana     |
                                 |  reports (M3)  |  |   dashboard    |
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
│   ├── architecture.md            # this file
│   └── runbooks/rollback.md       # operator procedure for rolling back a bad model
├── src/modelwatch/
│   ├── config.py                  # Settings (pydantic-settings), all env-driven
│   ├── schemas.py                 # Typed request/response models (pydantic)
│   ├── registry.py                # Resolve + load a model version from MLflow
│   ├── api/
│   │   ├── app.py                 # FastAPI app factory + lifespan (DB, models, drift job)
│   │   ├── lifecycle.py           # load_models(): resolve champion + challenger, swap in
│   │   ├── state.py               # AppState: settings, engine, log store, metrics, models
│   │   ├── deps.py                # Dependency accessors (predictor, log store, settings)
│   │   └── routes.py              # /predict /health /model /model/reload /metrics /drift
│   ├── db/
│   │   ├── models.py              # SQLAlchemy ORM: InferenceLog
│   │   └── session.py             # engine/session factory (SQLite dev, Postgres prod)
│   ├── services/
│   │   ├── predictor.py           # input validation, inference, latency, input stats
│   │   ├── inference_log.py       # write/read inference records
│   │   ├── metrics.py             # Prometheus registry: counters, histograms, model info, drift
│   │   ├── drift.py               # Evidently drift: window framing, typed report, HTML, metrics
│   │   └── summary.py             # aggregate metrics over a time window
│   ├── tools/
│   │   ├── simulate_traffic.py    # load generator: noisy Iris rows, invalid requests, drift, labels
│   │   ├── drift_report.py        # CLI drift run (for cron/CI); exit 2 when drift detected
│   │   └── rollback_simulation.py # promote degraded model -> observe -> policy -> roll back
│   └── training/
│       ├── data.py                # deterministic dataset loading + split
│       └── train.py               # reproducible training + MLflow logging + registration
├── tests/                         # pytest (unit + API integration on temp MLflow/SQLite)
├── docker/
│   ├── Dockerfile                 # API image
│   ├── mlflow/Dockerfile          # MLflow server with Postgres driver
│   ├── postgres/init.sql          # creates the `mlflow` database next to `modelwatch`
│   ├── prometheus/prometheus.yml  # scrapes api:8000/metrics every 5s
│   └── grafana/                   # provisioned Prometheus datasource + Model Overview dashboard
├── docker-compose.yml             # postgres + mlflow + api + prometheus + grafana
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
purpose: it is the ground truth that Prometheus/Grafana should agree with.

### 3.5 Metrics flow (`GET /metrics`)

Every app owns one `Metrics` object (`services/metrics.py`) bound to its own
Prometheus registry, so several apps can live in one process (tests) without
duplicate-timeseries errors. The predict handler records into it on every
outcome; an HTTP middleware times every request by *route template* (never the
raw URL, to keep cardinality bounded) and skips `/metrics` itself. Prometheus
scrapes the endpoint every 5 seconds; Grafana reads Prometheus.

| Metric | Type | Labels | Answers |
|---|---|---|---|
| `modelwatch_inference_requests_total` | counter | model_name, model_version, status (`ok`, `invalid_input`, `error`) | volume and error rate per version |
| `modelwatch_inference_latency_seconds` | histogram | model_name, model_version | model-only latency percentiles |
| `modelwatch_predictions_total` | counter | model_name, model_version, prediction | prediction distribution over time |
| `modelwatch_prediction_confidence` | histogram | model_name, model_version | confidence distribution; a drop is an early warning |
| `modelwatch_input_feature_value` | histogram | model_name, model_version, feature | input distribution per feature (rolling mean, shape) |
| `modelwatch_http_request_duration_seconds` | histogram | method, path, status_code | end-to-end latency and status mix per route |
| `modelwatch_model_info` | gauge (=1) | model_name, model_version, alias, run_id | which version is live, joinable to MLflow |
| `modelwatch_model_loaded` | gauge (0/1) | model_name | readiness, for alerting |
| `modelwatch_inference_log_writes_total` | counter | result (`ok`, `failed`) | whether the audit trail is intact |

Label sets for the live version are pre-created at startup so `rate()` reads 0
rather than "no data" before the first request of each kind.

The provisioned Grafana dashboard (`docker/grafana/dashboards/modelwatch.json`,
uid `modelwatch-overview`) has a `model_version` template variable and shows:
served version and readiness, inference count, error rate, p95 latency, log
write failures; inference rate by status; latency p50/p95/p99; prediction rate
and share by class; confidence heatmap and mean; input feature means; HTTP p95
and request rate by route and status code. Colours are fixed per entity
(status, class, feature) rather than assigned by series order, so a filter that
drops a series never repaints the rest.

`python -m modelwatch.tools.simulate_traffic` generates traffic for it: noisy
Iris rows at a configurable rate, a configurable share of malformed requests,
and an optional shift of the petal features to rehearse drift.

### 3.6 Drift flow (`GET /drift`, scheduled job)

```
training run ──► baseline/reference.csv (training features + target)
                          │  downloaded once at model load (LoadedModel.baseline)
                          ▼
   inference_logs ──► successful rows in window ──► current frame (model feature order)
                          │
                          ▼  fewer than DRIFT_MIN_ROWS -> status "insufficient_data"
                 Evidently ValueDrift per feature (Kolmogorov-Smirnov, threshold 0.05)
                          │
                          ▼
   DriftReportResponse: per-feature p-value / drifted flag / means, drift share,
   dataset_drift (share >= 0.5), status ok | drift_detected
                          │
            ┌─────────────┼───────────────────┐
            ▼             ▼                   ▼
     Prometheus gauges   GET /drift JSON   HTML report (scheduled job + CLI --html)
                                            served at GET /drift/report
```

`services/drift.py` owns the framing; Evidently owns the statistics. Three
entry points share one `DriftService.run()`: the on-demand endpoint, the
in-process scheduler started by the lifespan (`DRIFT_INTERVAL_SECONDS`, which
runs the computation in a worker thread and writes the HTML report), and the
CLI `modelwatch.tools.drift_report` for cron or CI. The reference is the model
version's own training frame, so a rollback or promotion automatically changes
the baseline being compared against.

Drift metrics: `modelwatch_drift_share`, `modelwatch_dataset_drift`,
`modelwatch_feature_drift_score{feature,stattest}`,
`modelwatch_feature_drifted{feature}`, `modelwatch_drift_current_rows`,
`modelwatch_drift_runs_total{status}`,
`modelwatch_drift_last_run_timestamp_seconds`. The dashboard's drift row shows
the dataset state, drifted share, window size, run age, per-feature p-values
against the 0.05 line, and a per-feature drift state timeline.

### 3.7 Champion / challenger and hot reload

```
registry aliases:   @champion -> v1        @challenger -> v2
                         │                       │
   startup / POST /model/reload: lifecycle.load_models(state)
                         │                       │
                         ▼                       ▼
                 Predictor (answers)     Predictor (shadow only)
                         │                       │
 POST /predict ─► champion result ─► challenger scores the same input
                         │                       │  (failure counted, never surfaced)
                         ▼                       ▼
                 PredictResponse        InferenceLog row gains challenger_version,
                 (champion only)        challenger_prediction/confidence/latency, agreement
```

The challenger never answers a client. Every successful champion prediction is
re-scored by the challenger on the same features; the row records both and
whether they agreed. `GET /metrics/summary` adds a `challenger` block
(versions, shadow count, agreement rate, latency percentiles, prediction
distribution, mean confidence); Prometheus adds
`modelwatch_shadow_predictions_total{champion_version,challenger_version,agreement}`,
`modelwatch_challenger_latency_seconds`, `modelwatch_challenger_predictions_total`,
`modelwatch_challenger_info`, `modelwatch_challenger_loaded` and
`modelwatch_shadow_errors_total`. If the challenger alias resolves to the
champion's own version, shadow scoring is switched off rather than scoring the
same model twice.

`POST /model/reload` re-resolves both aliases and swaps predictors in place, so
a promotion or rollback is an alias change in MLflow followed by one request.
The info gauges are cleared on reload so only the live versions read 1. Loaded
artifacts are cached per version (versions are immutable), so reloading a
version seen before is instant.

### 3.8 Delayed ground truth (`POST /feedback`)

```
POST /feedback {request_id, actual}
        │
        ▼
InferenceLogStore.record_feedback(request_id, actual)
        │  404 unknown id · 422 unknown label or request that never produced a prediction
        ▼
row.actual_label = actual
row.is_correct   = (prediction == actual)
row.challenger_correct = (challenger_prediction == actual)   # if shadow-scored
row.feedback_at  = now
        │
        ├─► Metrics.observe_feedback → modelwatch_feedback_total{model_version,outcome}
        │                               modelwatch_challenger_feedback_total{challenger_version,outcome}
        │   (only on first label: relabelling overwrites the row without re-counting)
        ▼
GET /metrics/summary → performance{labeled_count, correct_count, accuracy,
                                   per_class_accuracy, challenger_*}
```

Accuracy is computed over the rows in the window that carry a label, so the
summary and the dashboard compare champion and challenger on exactly the same
requests. Both models are graded against the same `actual`, which is the only
fair comparison a shadow deployment allows. The traffic simulator knows each
sampled row's true species and posts it (`--feedback-rate`, default 1.0) so the
performance row fills in without manual labelling.

### 3.9 Rollback (runbook + rehearsal)

```
 operator / rollback_simulation.py
        │
        │ 1. GET /model                      -> previous champion version
        │ 2. train --label-noise 0.8         -> degraded version (registered, no alias)
        │ 3. set alias champion=degraded ; POST /model/reload     "bad deploy"
        │ 4. labelled traffic (simulate_traffic, feedback_rate=1)
        │ 5. GET /metrics/summary?model_version=degraded , GET /drift
        │         └─► should_rollback(summary, drift, thresholds)
        │                 accuracy < 0.85 over >= 20 labels · mean confidence < 0.6
        │                 error rate > 0.5 · dataset drift          (any one fires)
        │ 6. set alias champion=previous ; POST /model/reload ; GET /model == previous
        ▼
 JSON report: versions, decision + reasons + signals, timestamped steps
```

The policy is a pure function over the two API bodies so it can be unit-tested
and reused by an alerting job. The summary's `model_version` filter matters:
without it the previous champion's recent traffic would dilute the degraded
version's accuracy and delay the decision. The simulation restores the
previous champion in a `finally` block, so a crash mid-rehearsal cannot leave
the bad model live. See [runbooks/rollback.md](runbooks/rollback.md) for the
manual procedure and the signal table.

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
| `CHALLENGER_ALIAS` | `challenger` | Alias shadow-scored on every request (optional) |
| `SHADOW_ENABLED` | `true` | Set `false` to never load a challenger |
| `DATABASE_URL` | `sqlite:///modelwatch.db` | Inference log store |
| `DRIFT_WINDOW_MINUTES` | `60` | Look-back window for drift runs |
| `DRIFT_MIN_ROWS` | `20` | Minimum successful predictions before a verdict |
| `DRIFT_INTERVAL_SECONDS` | `300` | Scheduled drift job period; `0` disables |
| `DRIFT_REPORT_DIR` | `reports/drift` | Where HTML drift reports are written |

Local dev uses SQLite for both stores so the whole thing runs with no services.
Docker Compose swaps both to PostgreSQL and a real MLflow server by env alone.

## 5. Milestone plan

| # | Milestone | Deliverable | Status |
|---|---|---|---|
| M1 | **Serve + track + log** | Reproducible training -> MLflow registry; API with `/predict`, `/health`, `/model`, `/metrics/summary`; typed schemas; inference logging to SQL; tests; Dockerfile + Compose (postgres, mlflow, api); CI | **done** |
| M2 | **Metrics pipeline** | `prometheus_client` instrumentation (`/metrics`): inference counters by version and status, latency/confidence/feature histograms, HTTP histogram by route, model-info gauge; Prometheus + Grafana in Compose; provisioned dashboard; traffic simulator | **done** |
| M3 | **Drift detection** | Evidently per-feature drift of recent `inference_logs` against the model version's own `baseline/reference.csv`; `GET /drift`, scheduled in-process job writing HTML (`GET /drift/report`) and Prometheus gauges; CLI for cron/CI; dashboard drift row | **done** |
| M4 | **Champion / challenger** | `@challenger` shadow-scores every request; rows record both predictions and agreement; `challenger` block in the summary; shadow/agreement/latency metrics and dashboard row; `POST /model/reload` swaps versions in place after an alias change | **done** |
| M5 | **Model performance** | `POST /feedback` attaches ground truth to a `request_id`; rows grade champion and challenger; `performance` block in the summary (overall, per class, challenger accuracy); feedback counters and a rolling-accuracy dashboard row; simulator posts true labels | **done** |
| M6 | **Rollback simulation** | `--label-noise` trains a knowingly degraded model; `tools/rollback_simulation.py` promotes it (alias + reload), sends labelled traffic, reads that version's `/metrics/summary` (`model_version` filter) and `/drift`, applies `should_rollback`, restores the previous champion and verifies; [runbook](runbooks/rollback.md) | **done** |

M1 is the smallest slice where every layer exists end to end and can be
exercised by a test. Everything after it adds a consumer of the data M1 already
records.

## 6. Non-goals (for now)

- Async/queued log writes (sync guarded writes are fine at demo volumes).
- Multi-process metrics. The API runs one uvicorn worker; scaling out needs
  `prometheus_client` multiprocess mode or per-replica scraping.
- Authentication on the API.
- Multi-model routing; one registered model name per deployment.
- GPU / PyTorch. The registry code is framework-agnostic via MLflow flavors,
  so swapping to a PyTorch model later touches only `training/`.
