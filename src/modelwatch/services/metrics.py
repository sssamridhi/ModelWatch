"""Prometheus metrics.

One `Metrics` instance per application, bound to its own `CollectorRegistry`, so that
several apps can coexist in one process (tests) without duplicate-timeseries errors.
The registry is rendered by `GET /metrics`.
"""

from __future__ import annotations

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from modelwatch.registry import LoadedModel
from modelwatch.schemas import DriftReportResponse
from modelwatch.services.predictor import PredictionResult

INFERENCE_STATUSES = ("ok", "invalid_input", "error")
LOG_WRITE_RESULTS = ("ok", "failed")

# Seconds. Inference on a small sklearn pipeline is sub-millisecond to a few ms.
LATENCY_BUCKETS = (0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5)
HTTP_BUCKETS = (0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0)
CONFIDENCE_BUCKETS = tuple(round(i / 10, 1) for i in range(1, 11))  # 0.1 .. 1.0
# Iris features are lengths in cm, 0-8. Dataset-specific; revisit when the model changes.
FEATURE_VALUE_BUCKETS = tuple(round(i / 2, 1) for i in range(0, 17))  # 0.0 .. 8.0

EXPOSITION_CONTENT_TYPE = CONTENT_TYPE_LATEST


class Metrics:
    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry if registry is not None else CollectorRegistry()
        reg = self.registry

        self.inference_requests = Counter(
            "modelwatch_inference_requests_total",
            "Prediction requests that reached the model, by outcome.",
            ["model_name", "model_version", "status"],
            registry=reg,
        )
        self.inference_latency = Histogram(
            "modelwatch_inference_latency_seconds",
            "Model inference time only (predict_proba), excluding I/O.",
            ["model_name", "model_version"],
            buckets=LATENCY_BUCKETS,
            registry=reg,
        )
        self.predictions = Counter(
            "modelwatch_predictions_total",
            "Successful predictions by predicted class.",
            ["model_name", "model_version", "prediction"],
            registry=reg,
        )
        self.confidence = Histogram(
            "modelwatch_prediction_confidence",
            "Confidence (max class probability) of successful predictions.",
            ["model_name", "model_version"],
            buckets=CONFIDENCE_BUCKETS,
            registry=reg,
        )
        self.input_feature_value = Histogram(
            "modelwatch_input_feature_value",
            "Distribution of each input feature's value on successful predictions.",
            ["model_name", "model_version", "feature"],
            buckets=FEATURE_VALUE_BUCKETS,
            registry=reg,
        )
        self.http_request_duration = Histogram(
            "modelwatch_http_request_duration_seconds",
            "End-to-end HTTP request time by route template and status code.",
            ["method", "path", "status_code"],
            buckets=HTTP_BUCKETS,
            registry=reg,
        )
        self.model_info = Gauge(
            "modelwatch_model_info",
            "Model version currently served. Value is always 1; labels carry the identity.",
            ["model_name", "model_version", "alias", "run_id"],
            registry=reg,
        )
        self.model_loaded = Gauge(
            "modelwatch_model_loaded",
            "1 when a model is loaded and serving, 0 when the API is degraded.",
            ["model_name"],
            registry=reg,
        )
        self.log_writes = Counter(
            "modelwatch_inference_log_writes_total",
            "Inference log write attempts by result.",
            ["result"],
            registry=reg,
        )

        # Challenger shadow scoring.
        self.challenger_loaded = Gauge(
            "modelwatch_challenger_loaded",
            "1 when a challenger version is loaded and shadow-scoring, else 0.",
            ["model_name"],
            registry=reg,
        )
        self.challenger_info = Gauge(
            "modelwatch_challenger_info",
            "Challenger version currently shadow-scoring. Value is always 1.",
            ["model_name", "model_version", "alias", "run_id"],
            registry=reg,
        )
        self.shadow_predictions = Counter(
            "modelwatch_shadow_predictions_total",
            "Requests shadow-scored by the challenger, by agreement with the champion.",
            ["model_name", "champion_version", "challenger_version", "agreement"],
            registry=reg,
        )
        self.challenger_latency = Histogram(
            "modelwatch_challenger_latency_seconds",
            "Challenger inference time only (predict_proba).",
            ["model_name", "model_version"],
            buckets=LATENCY_BUCKETS,
            registry=reg,
        )
        self.challenger_predictions = Counter(
            "modelwatch_challenger_predictions_total",
            "Challenger predictions by predicted class.",
            ["model_name", "model_version", "prediction"],
            registry=reg,
        )
        self.shadow_errors = Counter(
            "modelwatch_shadow_errors_total",
            "Challenger inference failures (never affect the client response).",
            ["model_name", "model_version"],
            registry=reg,
        )

        # Delayed ground truth (POST /feedback).
        self.feedback = Counter(
            "modelwatch_feedback_total",
            "Labelled predictions by outcome; accuracy = correct / (correct + incorrect).",
            ["model_name", "model_version", "outcome"],
            registry=reg,
        )
        self.challenger_feedback = Counter(
            "modelwatch_challenger_feedback_total",
            "Labelled challenger shadow predictions by outcome.",
            ["model_name", "model_version", "outcome"],
            registry=reg,
        )

        # Drift (updated by the scheduled job and by GET /drift).
        self.drift_share = Gauge(
            "modelwatch_drift_share",
            "Share of input features whose distribution drifted from the training baseline.",
            ["model_name", "model_version"],
            registry=reg,
        )
        self.dataset_drift = Gauge(
            "modelwatch_dataset_drift",
            "1 when dataset-level drift was detected on the last run, else 0.",
            ["model_name", "model_version"],
            registry=reg,
        )
        self.feature_drift_score = Gauge(
            "modelwatch_feature_drift_score",
            "Per-feature drift statistic from the last run (see stattest label).",
            ["model_name", "model_version", "feature", "stattest"],
            registry=reg,
        )
        self.feature_drifted = Gauge(
            "modelwatch_feature_drifted",
            "1 when the feature drifted on the last run, else 0.",
            ["model_name", "model_version", "feature"],
            registry=reg,
        )
        self.drift_current_rows = Gauge(
            "modelwatch_drift_current_rows",
            "Rows in the current window used by the last drift run.",
            ["model_name", "model_version"],
            registry=reg,
        )
        self.drift_runs = Counter(
            "modelwatch_drift_runs_total",
            "Drift computations by outcome status.",
            ["model_name", "model_version", "status"],
            registry=reg,
        )
        self.drift_last_run = Gauge(
            "modelwatch_drift_last_run_timestamp_seconds",
            "Unix time of the last drift computation.",
            ["model_name", "model_version"],
            registry=reg,
        )

    # -- lifecycle -----------------------------------------------------------------

    def set_model(self, model_name: str, loaded: LoadedModel | None) -> None:
        """Record which model (if any) is being served and pre-create its label sets.

        Pre-creating the counters makes `rate()` return 0 rather than "no data" before
        the first request of each kind arrives. Safe to call again after a reload: the
        info gauge is cleared so only the live version reads 1.
        """
        self.model_info.clear()
        if loaded is None:
            self.model_loaded.labels(model_name=model_name).set(0)
            return

        self.model_loaded.labels(model_name=loaded.name).set(1)
        self.model_info.labels(
            model_name=loaded.name,
            model_version=loaded.version,
            alias=loaded.alias or "",
            run_id=loaded.run_id,
        ).set(1)
        for status in INFERENCE_STATUSES:
            self.inference_requests.labels(loaded.name, loaded.version, status)
        for class_name in loaded.class_names:
            self.predictions.labels(loaded.name, loaded.version, class_name)
        for result in LOG_WRITE_RESULTS:
            self.log_writes.labels(result)

    def set_challenger(self, model_name: str, loaded: LoadedModel | None) -> None:
        self.challenger_info.clear()
        if loaded is None:
            self.challenger_loaded.labels(model_name=model_name).set(0)
            return
        self.challenger_loaded.labels(model_name=loaded.name).set(1)
        self.challenger_info.labels(
            model_name=loaded.name,
            model_version=loaded.version,
            alias=loaded.alias or "",
            run_id=loaded.run_id,
        ).set(1)
        for class_name in loaded.class_names:
            self.challenger_predictions.labels(loaded.name, loaded.version, class_name)

    def observe_shadow(
        self,
        champion: LoadedModel,
        challenger: LoadedModel,
        result: PredictionResult,
        *,
        agreement: bool,
    ) -> None:
        self.shadow_predictions.labels(
            champion.name, champion.version, challenger.version, str(agreement).lower()
        ).inc()
        self.challenger_latency.labels(challenger.name, challenger.version).observe(
            result.latency_ms / 1000.0
        )
        self.challenger_predictions.labels(
            challenger.name, challenger.version, result.prediction
        ).inc()

    def observe_shadow_error(self, challenger: LoadedModel) -> None:
        self.shadow_errors.labels(challenger.name, challenger.version).inc()

    def observe_feedback(
        self,
        model_name: str,
        model_version: str,
        is_correct: bool | None,
        *,
        challenger_version: str | None = None,
        challenger_correct: bool | None = None,
    ) -> None:
        if is_correct is not None:
            outcome = "correct" if is_correct else "incorrect"
            self.feedback.labels(model_name, model_version, outcome).inc()
        if challenger_version is not None and challenger_correct is not None:
            outcome = "correct" if challenger_correct else "incorrect"
            self.challenger_feedback.labels(model_name, challenger_version, outcome).inc()

    # -- per-request observations --------------------------------------------------

    def observe_prediction(self, loaded: LoadedModel, result: PredictionResult) -> None:
        name, version = loaded.name, loaded.version
        self.inference_requests.labels(name, version, "ok").inc()
        self.inference_latency.labels(name, version).observe(result.latency_ms / 1000.0)
        self.predictions.labels(name, version, result.prediction).inc()
        self.confidence.labels(name, version).observe(result.confidence)
        for feature, value in result.input_features.items():
            self.input_feature_value.labels(name, version, feature).observe(value)

    def observe_inference_error(self, loaded: LoadedModel, status: str) -> None:
        self.inference_requests.labels(loaded.name, loaded.version, status).inc()

    def observe_log_write(self, ok: bool) -> None:
        self.log_writes.labels("ok" if ok else "failed").inc()

    def observe_http(self, method: str, path: str, status_code: int, seconds: float) -> None:
        self.http_request_duration.labels(method, path, str(status_code)).observe(seconds)

    def observe_drift(self, report: DriftReportResponse) -> None:
        name, version = report.model_name, report.model_version
        self.drift_runs.labels(name, version, report.status).inc()
        self.drift_last_run.labels(name, version).set(report.computed_at.timestamp())
        self.drift_current_rows.labels(name, version).set(report.current_rows)
        if report.status not in ("ok", "drift_detected"):
            return
        self.drift_share.labels(name, version).set(report.drift_share)
        self.dataset_drift.labels(name, version).set(1 if report.dataset_drift else 0)
        for feature in report.features:
            self.feature_drift_score.labels(name, version, feature.feature, feature.stattest).set(
                feature.drift_score
            )
            self.feature_drifted.labels(name, version, feature.feature).set(
                1 if feature.drifted else 0
            )

    # -- exposition ----------------------------------------------------------------

    def render(self) -> bytes:
        return generate_latest(self.registry)
