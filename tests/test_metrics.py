"""Prometheus exposition: /metrics reflects model identity, predictions, errors and HTTP traffic."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from conftest import VALID_FEATURES, sqlite_url
from modelwatch.api.app import create_app
from modelwatch.config import Settings
from modelwatch.services.metrics import Metrics
from modelwatch.training.train import TrainResult

Sample = tuple[str, dict[str, str], float]


def scrape(client: TestClient) -> list[Sample]:
    response = client.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    return [
        (sample.name, dict(sample.labels), sample.value)
        for family in text_string_to_metric_families(response.text)
        for sample in family.samples
    ]


def value(samples: list[Sample], name: str, **labels: str) -> float:
    matches = [
        v
        for n, lbls, v in samples
        if n == name and all(lbls.get(k) == expected for k, expected in labels.items())
    ]
    assert matches, f"no sample {name} with labels {labels}"
    assert len(matches) == 1, f"ambiguous sample {name} with labels {labels}: {matches}"
    return matches[0]


def test_model_identity_is_exposed(client: TestClient, trained: TrainResult) -> None:
    samples = scrape(client)
    assert value(samples, "modelwatch_model_loaded", model_name=trained.model_name) == 1.0
    assert (
        value(
            samples,
            "modelwatch_model_info",
            model_name=trained.model_name,
            model_version=trained.model_version,
            alias="champion",
            run_id=trained.run_id,
        )
        == 1.0
    )
    # Counters are pre-created so rate() reads 0 rather than "no data" before traffic.
    for status in ("ok", "invalid_input", "error"):
        assert value(samples, "modelwatch_inference_requests_total", status=status) == 0.0
    for class_name in ("setosa", "versicolor", "virginica"):
        assert value(samples, "modelwatch_predictions_total", prediction=class_name) == 0.0


def test_predictions_and_errors_are_counted(client: TestClient, trained: TrainResult) -> None:
    for _ in range(2):
        assert client.post("/predict", json={"features": VALID_FEATURES}).status_code == 200
    assert client.post("/predict", json={"features": {"nope": 1.0}}).status_code == 422

    samples = scrape(client)
    version = trained.model_version

    assert value(samples, "modelwatch_inference_requests_total", status="ok") == 2.0
    assert value(samples, "modelwatch_inference_requests_total", status="invalid_input") == 1.0
    assert value(samples, "modelwatch_inference_requests_total", status="error") == 0.0

    assert value(samples, "modelwatch_predictions_total", prediction="setosa") == 2.0
    assert value(samples, "modelwatch_predictions_total", prediction="virginica") == 0.0

    latency_count = "modelwatch_inference_latency_seconds_count"
    assert value(samples, latency_count, model_version=version) == 2.0
    assert value(samples, "modelwatch_inference_latency_seconds_sum", model_version=version) > 0.0
    assert value(samples, "modelwatch_prediction_confidence_count", model_version=version) == 2.0
    # +Inf bucket of the confidence histogram sees every observation.
    assert value(samples, "modelwatch_prediction_confidence_bucket", le="+Inf") == 2.0

    for feature, expected in VALID_FEATURES.items():
        assert value(samples, "modelwatch_input_feature_value_count", feature=feature) == 2.0
        assert value(samples, "modelwatch_input_feature_value_sum", feature=feature) == (
            pytest.approx(2 * expected)
        )

    assert value(samples, "modelwatch_inference_log_writes_total", result="ok") == 3.0
    assert value(samples, "modelwatch_inference_log_writes_total", result="failed") == 0.0


def test_http_requests_are_timed_by_route_template(client: TestClient) -> None:
    client.get("/health")
    client.post("/predict", json={"features": VALID_FEATURES})
    client.post("/predict", json={"features": {"nope": 1.0}})
    client.get("/metrics/summary", params={"window_minutes": 5})
    client.get("/does-not-exist")

    samples = scrape(client)
    count = "modelwatch_http_request_duration_seconds_count"
    assert value(samples, count, method="GET", path="/health", status_code="200") == 1.0
    assert value(samples, count, method="POST", path="/predict", status_code="200") == 1.0
    assert value(samples, count, method="POST", path="/predict", status_code="422") == 1.0
    assert value(samples, count, method="GET", path="/metrics/summary", status_code="200") == 1.0
    assert value(samples, count, method="GET", path="unmatched", status_code="404") == 1.0
    # Scraping itself is not measured.
    assert not any(n == count and lbls.get("path") == "/metrics" for n, lbls, _ in samples)


@pytest.fixture
def degraded_client(settings: Settings, tmp_path: Path) -> Iterator[TestClient]:
    broken = settings.model_copy(
        update={
            "model_alias": "does-not-exist",
            "database_url": sqlite_url(tmp_path / "degraded.db"),
        }
    )
    with TestClient(create_app(broken)) as test_client:
        yield test_client


def test_degraded_app_reports_model_not_loaded(
    degraded_client: TestClient, settings: Settings
) -> None:
    samples = scrape(degraded_client)
    assert value(samples, "modelwatch_model_loaded", model_name=settings.model_name) == 0.0
    assert not any(n == "modelwatch_model_info" for n, _, _ in samples)


def test_each_app_has_its_own_registry() -> None:
    a, b = Metrics(), Metrics()
    a.observe_log_write(ok=False)
    assert b'modelwatch_inference_log_writes_total{result="failed"} 1.0' in a.render()
    assert b'result="failed"} 1.0' not in b.render()
