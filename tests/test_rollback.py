"""Rollback rehearsal: the policy on its own, and the whole promote -> observe -> roll back loop."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from mlflow.tracking import MlflowClient

from conftest import TEST_ALIAS, TEST_CHALLENGER_ALIAS
from modelwatch.config import Settings
from modelwatch.tools.rollback_simulation import (
    RollbackSimulation,
    RollbackSimulationConfig,
    RollbackThresholds,
    should_rollback,
)
from modelwatch.training.train import TrainResult

# -- policy -------------------------------------------------------------------------------


def _summary(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "inference_count": 100,
        "error_rate": 0.0,
        "mean_confidence": 0.95,
        "performance": {"labeled_count": 100, "accuracy": 0.97, "challenger_accuracy": 0.9},
    }
    base.update(overrides)
    return base


def _drift(detected: bool) -> dict[str, Any]:
    return {
        "status": "drift_detected" if detected else "ok",
        "dataset_drift": detected,
        "drifted_features": ["petal_length", "petal_width"] if detected else [],
    }


def test_healthy_model_is_kept() -> None:
    decision = should_rollback(_summary(), _drift(False))
    assert decision.rollback is False
    assert decision.reasons == []
    assert decision.signals["accuracy"] == 0.97


def test_low_accuracy_triggers_rollback() -> None:
    decision = should_rollback(
        _summary(performance={"labeled_count": 40, "accuracy": 0.5}), _drift(False)
    )
    assert decision.rollback is True
    assert any("accuracy" in r for r in decision.reasons)


def test_accuracy_needs_enough_labels() -> None:
    few = _summary(performance={"labeled_count": 5, "accuracy": 0.2})
    assert should_rollback(few, None, RollbackThresholds(min_labeled=20)).rollback is False
    assert should_rollback(few, None, RollbackThresholds(min_labeled=5)).rollback is True


def test_confidence_errors_and_drift_each_trigger() -> None:
    assert should_rollback(_summary(mean_confidence=0.4), None).rollback is True
    assert should_rollback(_summary(error_rate=0.9), None).rollback is True
    assert should_rollback(_summary(), _drift(True)).rollback is True
    assert (
        should_rollback(_summary(), _drift(True), RollbackThresholds(drift_triggers=False)).rollback
        is False
    )


def test_policy_without_feedback_or_drift_keeps_model() -> None:
    assert should_rollback(_summary(performance=None), None).rollback is False


# -- end to end ---------------------------------------------------------------------------


@pytest.fixture
def aliases_restored(
    settings: Settings, trained: TrainResult, challenger: TrainResult
) -> Iterator[MlflowClient]:
    """Whatever the simulation does, leave the registry as other tests expect it."""
    mlflow_client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)
    try:
        yield mlflow_client
    finally:
        mlflow_client.set_registered_model_alias(
            settings.model_name, TEST_ALIAS, trained.model_version
        )
        mlflow_client.set_registered_model_alias(
            settings.model_name, TEST_CHALLENGER_ALIAS, challenger.model_version
        )


def test_simulation_promotes_degraded_model_then_rolls_back(
    client: TestClient,
    settings: Settings,
    trained: TrainResult,
    aliases_restored: MlflowClient,
    tmp_path: Path,
) -> None:
    report = tmp_path / "rollback.json"
    config = RollbackSimulationConfig(
        duration=2.5,
        rate=30.0,
        label_noise=0.8,
        window_minutes=5,
        thresholds=RollbackThresholds(min_labeled=20, min_accuracy=0.85, drift_triggers=False),
        report_path=report,
    )
    simulation = RollbackSimulation(config, settings, client=client, mlflow_client=aliases_restored)

    result = simulation.run()

    assert result.previous_version == trained.model_version
    assert result.degraded_version != trained.model_version
    assert result.restored_version == trained.model_version
    assert result.caught is True, result.decision
    assert any("accuracy" in reason for reason in result.decision.reasons)
    assert result.decision.signals["labeled_count"] >= 20
    assert result.decision.signals["accuracy"] < 0.85

    # The API serves the old champion again and the registry alias agrees.
    assert client.get("/model").json()["version"] == trained.model_version
    alias = aliases_restored.get_model_version_by_alias(settings.model_name, TEST_ALIAS)
    assert str(alias.version) == trained.model_version

    # The degraded version's own window is separable from the champion's.
    degraded = client.get(
        "/metrics/summary", params={"window_minutes": 5, "model_version": result.degraded_version}
    ).json()
    assert degraded["model_versions"] == {result.degraded_version: degraded["inference_count"]}
    assert degraded["performance"]["accuracy"] < 0.85

    names = [step["step"] for step in result.steps]
    assert names == [
        "record_champion",
        "train_degraded",
        "promote_degraded",
        "traffic",
        "observe",
        "rollback",
    ]
    assert report.exists()
