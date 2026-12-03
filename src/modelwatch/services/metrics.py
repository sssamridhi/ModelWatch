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

    # -- lifecycle -----------------------------------------------------------------

    def set_model(self, model_name: str, loaded: LoadedModel | None) -> None:
        """Record which model (if any) is being served and pre-create its label sets.

        Pre-creating the counters makes `rate()` return 0 rather than "no data" before
        the first request of each kind arrives.
        """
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

    # -- exposition ----------------------------------------------------------------

    def render(self) -> bytes:
        return generate_latest(self.registry)
