# Runbook: rolling back a bad model

Use this when the champion model is misbehaving in production: accuracy on
labelled traffic has dropped, confidence has collapsed, inputs have drifted
away from the training baseline, or the error rate has spiked.

A rollback in ModelWatch is **an alias change in the MLflow registry followed
by one HTTP request**. No image rebuild, no restart, no config change.

## 1. Confirm the signal

Check the signals the rollback policy uses. Each one is available in three
places (API, Prometheus, Grafana); use whichever is closest.

| Signal | API | Prometheus | Dashboard panel |
|---|---|---|---|
| Accuracy on labelled traffic | `GET /metrics/summary?window_minutes=15` -> `performance.accuracy`, `performance.labeled_count` | `modelwatch_feedback_total{outcome}` | Accuracy (labelled, 15m); Rolling accuracy |
| Mean confidence | `GET /metrics/summary` -> `mean_confidence` | `modelwatch_prediction_confidence` | Mean prediction confidence |
| Error rate | `GET /metrics/summary` -> `error_rate`, `errors_by_type` | `modelwatch_inference_requests_total{status}` | Error rate (5m); Inference rate by status |
| Input drift | `GET /drift?window_minutes=60` -> `status`, `drifted_features` | `modelwatch_dataset_drift`, `modelwatch_feature_drifted{feature}` | Drift row |
| Which version is live | `GET /model` -> `version` | `modelwatch_model_info{model_version}` | Served version |

Restrict the summary to the suspect version so the previous champion's traffic
does not mask the problem:

```bash
curl -s 'http://127.0.0.1:8000/metrics/summary?window_minutes=15&model_version=7' | jq .performance
```

The default policy, encoded in `modelwatch.tools.rollback_simulation.should_rollback`,
rolls back when **any** of these holds:

| Check | Default threshold |
|---|---|
| accuracy below threshold with enough labels | accuracy < 0.85 over >= 20 labelled predictions |
| mean confidence below threshold | < 0.60 |
| error rate above threshold | > 0.50 |
| dataset drift detected | `dataset_drift == true` (at least half the features drifted) |

Drift on its own means the **inputs** changed, not necessarily the model; it
is a rollback signal only if the previous champion was trained on data closer
to what is arriving now. If the world changed, retraining is the fix, not a
rollback.

## 2. Find the version to roll back to

```bash
curl -s http://127.0.0.1:8000/model | jq '{version, alias, run_id}'
```

Then in the MLflow UI (http://localhost:5000 under Compose) open the registered
model `modelwatch-iris-classifier` and pick the previous version, or list them:

```bash
python - <<'EOF'
from mlflow.tracking import MlflowClient
c = MlflowClient()
for mv in sorted(c.search_model_versions("name='modelwatch-iris-classifier'"), key=lambda m: int(m.version)):
    print(mv.version, mv.aliases, mv.run_id)
EOF
```

Each version's own holdout metrics are in its run (`accuracy`, `f1_macro`,
`log_loss`) and in `GET /model` -> `training_metrics` while it is served.

## 3. Re-point the alias

```bash
python -c "from mlflow.tracking import MlflowClient; MlflowClient().set_registered_model_alias('modelwatch-iris-classifier', 'champion', '6')"
```

Or in the MLflow UI: model -> version -> *Add alias* -> `champion` (the alias
moves; a version can hold many aliases, an alias points at one version).

## 4. Reload the API

```bash
curl -s -X POST http://127.0.0.1:8000/model/reload | jq
```

The response says what changed:

```json
{
  "champion":   {"previous_version": "7", "version": "6", "changed": true},
  "challenger": {"previous_version": "5", "version": "5", "changed": false},
  "model_error": null
}
```

A non-null `model_error` means the new alias could not be loaded and the API
kept serving the old version. Fix the alias and reload again.

## 5. Verify

- `GET /model` reports the restored version.
- `modelwatch_model_info{model_version="6"}` is 1 and the "Served version"
  panel changed.
- `GET /metrics/summary?window_minutes=5&model_version=6` shows accuracy
  recovering as labelled traffic arrives.
- The inference log keeps both versions' rows, so the incident can be analysed
  afterwards (`model_versions` in the summary; `model_version` column in
  `inference_logs`).

## 6. Afterwards

- Keep the bad version registered; its run holds the evidence. Optionally tag
  it in MLflow (`rolled_back=true`, reason).
- If a challenger caused the regression, remove its alias or point
  `challenger` at a new candidate; the next reload picks it up.
- Decide whether the fix is a retrain (drift, label shift) or a code fix.

## Rehearsal

The whole loop can be exercised against a running API in about a minute. The
script trains a deliberately degraded model (a seeded share of training labels
is shifted to the next class), promotes it, sends labelled traffic, applies the
policy above to that version's own window, and restores the previous champion
whether or not the policy fired:

```bash
python -m modelwatch.tools.rollback_simulation --url http://127.0.0.1:8000 --duration 60 --report reports/rollback.json
```

Exit code 0 means the policy caught the degradation, 1 means it missed it,
2 means a step failed (the previous champion is still restored). Watch the
"Served version", "Accuracy" and "Rolling accuracy" panels while it runs: the
version flips, accuracy falls off a cliff, the version flips back.

Thresholds are flags (`--min-accuracy`, `--min-labeled`, `--min-confidence`,
`--max-error-rate`, `--ignore-drift`); `--label-noise 0.3` produces a model
that is only slightly worse, which is a good way to find out how many labels
your policy needs before it is confident.
