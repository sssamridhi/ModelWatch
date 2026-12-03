"""Champion/challenger: shadow scoring, agreement reporting, and hot reload on alias change."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient

from conftest import TEST_ALIAS, TEST_CHALLENGER_ALIAS, VALID_FEATURES
from modelwatch.config import Settings
from modelwatch.db.session import create_engine_from_url, make_session_factory
from modelwatch.services.inference_log import InferenceLogStore
from modelwatch.training.train import TrainResult


@pytest.fixture
def log_store(settings: Settings) -> InferenceLogStore:
    return InferenceLogStore(make_session_factory(create_engine_from_url(settings.database_url)))


def test_model_and_health_report_challenger(
    client: TestClient, trained: TrainResult, challenger: TrainResult
) -> None:
    assert challenger.model_version != trained.model_version

    model = client.get("/model").json()
    assert model["version"] == trained.model_version
    assert model["challenger"]["version"] == challenger.model_version
    assert model["challenger"]["alias"] == TEST_CHALLENGER_ALIAS
    assert model["challenger"]["run_id"] == challenger.run_id
    assert model["challenger"]["training_params"]["C"] == "0.05"

    health = client.get("/health").json()
    assert health["challenger_loaded"] is True
    assert health["challenger_version"] == challenger.model_version


def test_prediction_is_shadow_scored_and_logged(
    client: TestClient, challenger: TrainResult, log_store: InferenceLogStore
) -> None:
    response = client.post("/predict", json={"features": VALID_FEATURES})
    assert response.status_code == 200
    body = response.json()
    # The client never sees the challenger.
    assert "challenger" not in body and "shadow" not in body

    row = log_store.get(body["request_id"])
    assert row is not None
    assert row.challenger_version == challenger.model_version
    assert row.challenger_prediction in {"setosa", "versicolor", "virginica"}
    assert row.challenger_confidence is not None and 0.0 <= row.challenger_confidence <= 1.0
    assert row.challenger_latency_ms is not None and row.challenger_latency_ms >= 0.0
    assert row.agreement == (row.challenger_prediction == row.prediction)


def test_summary_and_metrics_include_agreement(
    client: TestClient, trained: TrainResult, challenger: TrainResult
) -> None:
    for _ in range(4):
        assert client.post("/predict", json={"features": VALID_FEATURES}).status_code == 200
    assert client.post("/predict", json={"features": {"nope": 1.0}}).status_code == 422

    summary = client.get("/metrics/summary", params={"window_minutes": 5}).json()
    block = summary["challenger"]
    assert block is not None
    assert block["versions"] == {challenger.model_version: 4}
    assert block["shadow_count"] == 4
    assert 0.0 <= block["agreement_rate"] <= 1.0
    assert block["agreement_count"] == round(block["agreement_rate"] * 4)
    assert block["latency_ms"]["p50"] is not None
    assert sum(block["prediction_distribution"].values()) == 4
    # Champion-side numbers are unchanged by shadow scoring.
    assert summary["model_versions"] == {trained.model_version: 5}

    exposition = client.get("/metrics").text
    assert (
        f'modelwatch_challenger_info{{alias="{TEST_CHALLENGER_ALIAS}",'
        f'model_name="{trained.model_name}",model_version="{challenger.model_version}"'
    ) in exposition
    assert f'challenger_version="{challenger.model_version}"' in exposition
    assert "modelwatch_shadow_predictions_total{" in exposition
    assert "modelwatch_challenger_latency_seconds_count{" in exposition
    assert f'modelwatch_challenger_loaded{{model_name="{trained.model_name}"}} 1.0' in exposition


@pytest.fixture
def promoted_then_restored(
    settings: Settings, trained: TrainResult, challenger: TrainResult
) -> Iterator[MlflowClient]:
    """Point @champion at the challenger version for one test, then put it back."""
    mlflow_client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    mlflow_client.set_registered_model_alias(
        settings.model_name, TEST_ALIAS, challenger.model_version
    )
    try:
        yield mlflow_client
    finally:
        mlflow_client.set_registered_model_alias(
            settings.model_name, TEST_ALIAS, trained.model_version
        )
        mlflow_client.set_registered_model_alias(
            settings.model_name, TEST_CHALLENGER_ALIAS, challenger.model_version
        )


def test_reload_follows_alias_changes(
    client: TestClient,
    trained: TrainResult,
    challenger: TrainResult,
    promoted_then_restored: MlflowClient,
) -> None:
    # Still serving the old champion until reload is requested.
    assert client.get("/model").json()["version"] == trained.model_version

    reload = client.post("/model/reload")
    assert reload.status_code == 200, reload.text
    body = reload.json()
    assert body["champion"] == {
        "previous_version": trained.model_version,
        "version": challenger.model_version,
        "changed": True,
    }
    # Champion and challenger aliases now point at the same version: no shadow scoring.
    assert body["challenger"]["version"] is None
    assert body["model_error"] is None

    model = client.get("/model").json()
    assert model["version"] == challenger.model_version
    assert model["challenger"] is None

    exposition = client.get("/metrics").text
    assert f'model_version="{challenger.model_version}",run_id="{challenger.run_id}"}} 1.0' in (
        exposition
    )
    assert (
        f'modelwatch_model_info{{alias="champion",model_name="{trained.model_name}",'
        f'model_version="{trained.model_version}"' not in exposition
    )

    # Roll back: alias restored by the fixture is picked up by another reload.
    promoted_then_restored.set_registered_model_alias(
        trained.model_name, TEST_ALIAS, trained.model_version
    )
    rollback = client.post("/model/reload").json()
    assert rollback["champion"]["version"] == trained.model_version
    assert rollback["champion"]["changed"] is True
    assert rollback["challenger"]["version"] == challenger.model_version
    assert client.get("/model").json()["version"] == trained.model_version


def test_reload_without_changes_is_a_noop(client: TestClient, trained: TrainResult) -> None:
    body = client.post("/model/reload").json()
    assert body["champion"]["changed"] is False
    assert body["champion"]["version"] == trained.model_version
    assert body["challenger"]["changed"] is False
