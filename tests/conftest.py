"""Shared fixtures: a temp MLflow store with one trained model, and an API client on temp SQLite."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from modelwatch.api.app import create_app
from modelwatch.config import Settings
from modelwatch.training.train import TrainConfig, TrainResult, train

TEST_MODEL_NAME = "test-iris-classifier"
TEST_ALIAS = "champion"
TEST_CHALLENGER_ALIAS = "challenger"

VALID_FEATURES = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4,
    "petal_width": 0.2,
}


def sqlite_url(path: Path) -> str:
    return f"sqlite:///{path.as_posix()}"


@pytest.fixture(scope="session")
def mlflow_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return tmp_path_factory.mktemp("mlflow")


@pytest.fixture(scope="session")
def tracking_uri(mlflow_root: Path) -> str:
    return sqlite_url(mlflow_root / "mlflow.db")


@pytest.fixture(scope="session")
def train_config(tracking_uri: str, mlflow_root: Path) -> TrainConfig:
    return TrainConfig(
        tracking_uri=tracking_uri,
        experiment="test-experiment",
        model_name=TEST_MODEL_NAME,
        alias=TEST_ALIAS,
        artifact_location=(mlflow_root / "artifacts").as_posix(),
    )


@pytest.fixture(scope="session")
def trained(train_config: TrainConfig) -> TrainResult:
    """Train once per test session; every API test loads this registered version."""
    return train(train_config)


@pytest.fixture(scope="session")
def challenger(trained: TrainResult, train_config: TrainConfig) -> TrainResult:
    """A second, more regularised version registered under the challenger alias."""
    config = TrainConfig(
        tracking_uri=train_config.tracking_uri,
        experiment=train_config.experiment,
        model_name=train_config.model_name,
        alias=TEST_CHALLENGER_ALIAS,
        artifact_location=train_config.artifact_location,
        c=0.05,
        seed=7,
    )
    return train(config)


@pytest.fixture
def settings(
    trained: TrainResult, challenger: TrainResult, tracking_uri: str, tmp_path: Path
) -> Settings:
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        mlflow_tracking_uri=tracking_uri,
        model_name=trained.model_name,
        model_alias=TEST_ALIAS,
        challenger_alias=TEST_CHALLENGER_ALIAS,
        database_url=sqlite_url(tmp_path / "inference.db"),
        log_level="WARNING",
        drift_interval_seconds=0,  # no background job in tests
        drift_report_dir=str(tmp_path / "reports"),
    )


@pytest.fixture
def client(settings: Settings) -> Iterator[TestClient]:
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client
