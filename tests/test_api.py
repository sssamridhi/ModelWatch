"""API integration tests against a real registered model and a temp SQLite log store."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from conftest import TEST_ALIAS, VALID_FEATURES, sqlite_url
from modelwatch.api.app import create_app
from modelwatch.config import Settings
from modelwatch.db.session import create_engine_from_url, make_session_factory
from modelwatch.services.inference_log import InferenceLogStore
from modelwatch.training.train import TrainResult


@pytest.fixture
def log_store(settings: Settings) -> InferenceLogStore:
    return InferenceLogStore(make_session_factory(create_engine_from_url(settings.database_url)))


def test_health_ok(client: TestClient, trained: TrainResult) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["database_ok"] is True
    assert body["model_version"] == trained.model_version


def test_model_info(client: TestClient, trained: TrainResult) -> None:
    response = client.get("/model")
    assert response.status_code == 200
    body = response.json()
    assert body["name"] == trained.model_name
    assert body["version"] == trained.model_version
    assert body["alias"] == TEST_ALIAS
    assert body["run_id"] == trained.run_id
    assert body["flavor"] == "sklearn"
    assert body["feature_names"] == list(VALID_FEATURES)
    assert body["class_names"] == ["setosa", "versicolor", "virginica"]
    assert body["training_metrics"]["accuracy"] == pytest.approx(trained.metrics["accuracy"])
    assert body["training_params"]["model_type"] == "LogisticRegression"


def test_predict_success_is_logged(
    client: TestClient, trained: TrainResult, log_store: InferenceLogStore
) -> None:
    response = client.post("/predict", json={"features": VALID_FEATURES})
    assert response.status_code == 200, response.text
    body = response.json()

    assert body["prediction"] == "setosa"
    assert 0.0 <= body["confidence"] <= 1.0
    assert body["model_version"] == trained.model_version
    assert set(body["probabilities"]) == {"setosa", "versicolor", "virginica"}
    assert body["latency_ms"] >= 0.0

    row = log_store.get(body["request_id"])
    assert row is not None
    assert row.status == "ok"
    assert row.prediction == "setosa"
    assert row.model_version == trained.model_version
    assert row.input_features == VALID_FEATURES
    assert row.input_stats is not None and row.input_stats["n_features"] == 4
    assert row.confidence == pytest.approx(body["confidence"])
    assert row.latency_ms == pytest.approx(body["latency_ms"])
    assert row.error_message is None


def test_predict_wrong_features_is_422_and_logged(
    client: TestClient, log_store: InferenceLogStore
) -> None:
    response = client.post("/predict", json={"features": {"sepal_length": 1.0, "bogus": 2.0}})
    assert response.status_code == 422
    assert "missing features" in response.json()["detail"]
    assert "unexpected features" in response.json()["detail"]

    assert log_store.count() == 1
    now = datetime.now(timezone.utc)
    rows = log_store.fetch_window(since=now - timedelta(minutes=1), until=now)
    assert len(rows) == 1
    assert rows[0].status == "error"
    assert rows[0].error_type == "invalid_input"
    assert rows[0].prediction is None


def test_predict_type_error_is_422_not_logged(
    client: TestClient, log_store: InferenceLogStore
) -> None:
    response = client.post("/predict", json={"features": {"sepal_length": "tall"}})
    assert response.status_code == 422
    assert log_store.count() == 0


def test_metrics_summary_reflects_traffic(client: TestClient, trained: TrainResult) -> None:
    for _ in range(3):
        assert client.post("/predict", json={"features": VALID_FEATURES}).status_code == 200
    virginica = {"sepal_length": 7.7, "sepal_width": 3.0, "petal_length": 6.1, "petal_width": 2.3}
    assert client.post("/predict", json={"features": virginica}).status_code == 200
    assert client.post("/predict", json={"features": {"nope": 1.0}}).status_code == 422

    response = client.get("/metrics/summary", params={"window_minutes": 5})
    assert response.status_code == 200
    body = response.json()

    assert body["window_minutes"] == 5
    assert body["inference_count"] == 5
    assert body["success_count"] == 4
    assert body["error_count"] == 1
    assert body["error_rate"] == pytest.approx(0.2)
    assert body["prediction_distribution"] == {"setosa": 3, "virginica": 1}
    assert body["model_versions"] == {trained.model_version: 5}
    assert body["errors_by_type"] == {"invalid_input": 1}
    assert body["latency_ms"]["p50"] is not None
    assert body["latency_ms"]["p99"] >= body["latency_ms"]["p50"]
    assert 0.0 < body["mean_confidence"] <= 1.0


def test_metrics_summary_uses_default_window(client: TestClient) -> None:
    response = client.get("/metrics/summary")
    assert response.status_code == 200
    assert response.json()["window_minutes"] == 60
    assert response.json()["inference_count"] == 0


def test_metrics_summary_rejects_bad_window(client: TestClient) -> None:
    assert client.get("/metrics/summary", params={"window_minutes": 0}).status_code == 422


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


def test_degraded_when_model_missing(degraded_client: TestClient) -> None:
    health = degraded_client.get("/health")
    assert health.status_code == 503
    body = health.json()
    assert body["status"] == "degraded"
    assert body["model_loaded"] is False
    assert body["database_ok"] is True
    assert "does-not-exist" in body["detail"]

    assert degraded_client.get("/model").status_code == 503
    predict = degraded_client.post("/predict", json={"features": VALID_FEATURES})
    assert predict.status_code == 503
    assert "model not loaded" in predict.json()["detail"]

    # Summary still works without a model: it only needs the log store.
    assert degraded_client.get("/metrics/summary").status_code == 200
