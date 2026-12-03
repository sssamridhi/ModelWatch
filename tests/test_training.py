"""Training pipeline: reproducible, tracked, registered, aliased."""

from __future__ import annotations

import json

import pytest
from mlflow.tracking import MlflowClient

from modelwatch.training.data import FEATURE_NAMES, load_dataset
from modelwatch.training.train import (
    BASELINE_ARTIFACT_PATH,
    TrainConfig,
    TrainResult,
    build_pipeline,
    corrupt_labels,
    evaluate,
)


def test_dataset_split_is_deterministic() -> None:
    a = load_dataset(seed=42)
    b = load_dataset(seed=42)
    assert a.x_train.equals(b.x_train)
    assert a.y_test.equals(b.y_test)
    assert a.feature_names == FEATURE_NAMES
    assert a.class_names == ["setosa", "versicolor", "virginica"]


def test_training_is_reproducible() -> None:
    config = TrainConfig(tracking_uri="unused", experiment="x", model_name="x")
    data = load_dataset(seed=config.seed, test_size=config.test_size)
    m1 = evaluate(build_pipeline(config).fit(data.x_train, data.y_train), data)
    m2 = evaluate(build_pipeline(config).fit(data.x_train, data.y_train), data)
    assert m1 == m2


def test_train_registers_and_aliases_model(
    trained: TrainResult, train_config: TrainConfig, tracking_uri: str
) -> None:
    assert trained.metrics["accuracy"] >= 0.9
    assert trained.alias == train_config.alias

    client = MlflowClient(tracking_uri=tracking_uri)
    mv = client.get_model_version_by_alias(trained.model_name, train_config.alias or "")
    assert str(mv.version) == trained.model_version
    assert mv.run_id == trained.run_id

    run = client.get_run(trained.run_id)
    assert run.data.params["model_type"] == "LogisticRegression"
    assert run.data.params["seed"] == str(train_config.seed)
    assert json.loads(run.data.tags["feature_names"]) == FEATURE_NAMES
    assert set(run.data.metrics) == {"accuracy", "f1_macro", "log_loss"}

    artifact_paths = {a.path for a in client.list_artifacts(trained.run_id, "baseline")}
    assert BASELINE_ARTIFACT_PATH in artifact_paths


def test_corrupt_labels_shifts_a_seeded_share() -> None:
    data = load_dataset(test_size=0.25, seed=42)
    shifted = corrupt_labels(data.y_train, 0.8, data.class_names, seed=1)

    assert len(shifted) == len(data.y_train)
    changed = int((shifted.values != data.y_train.values).sum())
    assert changed == round(0.8 * len(data.y_train))
    assert set(shifted.unique()) <= set(data.class_names)
    # Deterministic for a seed, and a no-op at zero noise.
    assert shifted.equals(corrupt_labels(data.y_train, 0.8, data.class_names, seed=1))
    assert corrupt_labels(data.y_train, 0.0, data.class_names, seed=1) is data.y_train
    with pytest.raises(ValueError):
        corrupt_labels(data.y_train, 1.5, data.class_names, seed=1)
