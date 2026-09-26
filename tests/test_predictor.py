"""Unit tests for the Predictor: no MLflow, a tiny in-memory sklearn model."""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from modelwatch.registry import LoadedModel
from modelwatch.services.predictor import InvalidInputError, Predictor, compute_input_stats
from modelwatch.training.data import load_dataset


@pytest.fixture(scope="module")
def predictor() -> Predictor:
    data = load_dataset(seed=0)
    pipeline = Pipeline([("clf", LogisticRegression(max_iter=300))]).fit(data.x_train, data.y_train)
    loaded = LoadedModel(
        model=pipeline,
        name="unit",
        version="0",
        alias=None,
        run_id="",
        source_uri="memory",
        flavor="sklearn",
        feature_names=data.feature_names,
        class_names=data.class_names,
        loaded_at=datetime.now(timezone.utc),
    )
    return Predictor(loaded)


def test_compute_input_stats() -> None:
    stats = compute_input_stats([1.0, 2.0, 3.0, 4.0])
    assert stats["n_features"] == 4
    assert stats["mean"] == pytest.approx(2.5)
    assert stats["min"] == 1.0
    assert stats["max"] == 4.0
    assert stats["std"] == pytest.approx(1.118, abs=1e-3)


def test_predict_returns_consistent_result(predictor: Predictor) -> None:
    result = predictor.predict(
        {"petal_width": 0.2, "sepal_length": 5.1, "petal_length": 1.4, "sepal_width": 3.5}
    )
    assert result.prediction in predictor.class_names
    assert 0.0 <= result.confidence <= 1.0
    assert result.confidence == pytest.approx(max(result.probabilities.values()))
    assert sum(result.probabilities.values()) == pytest.approx(1.0)
    assert result.latency_ms >= 0.0
    # Features are re-ordered to the model's feature order regardless of input order.
    assert list(result.input_features) == predictor.feature_names
    assert result.input_stats["n_features"] == 4


def test_missing_feature_is_rejected(predictor: Predictor) -> None:
    with pytest.raises(InvalidInputError, match="missing features"):
        predictor.predict({"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4})


def test_extra_feature_is_rejected(predictor: Predictor) -> None:
    with pytest.raises(InvalidInputError, match="unexpected features"):
        predictor.predict(
            {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
                "colour": 1.0,
            }
        )


def test_non_finite_feature_is_rejected(predictor: Predictor) -> None:
    with pytest.raises(InvalidInputError, match="finite"):
        predictor.predict(
            {
                "sepal_length": float("nan"),
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            }
        )
