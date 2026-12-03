"""Delayed ground truth: POST /feedback grades champion and challenger; summary reports accuracy."""

from __future__ import annotations

from fastapi.testclient import TestClient

from conftest import VALID_FEATURES
from modelwatch.training.train import TrainResult

VIRGINICA = {"sepal_length": 7.7, "sepal_width": 3.0, "petal_length": 6.1, "petal_width": 2.3}


def _predict(client: TestClient, features: dict[str, float]) -> dict[str, object]:
    response = client.post("/predict", json={"features": features})
    assert response.status_code == 200, response.text
    return dict(response.json())


def _label(client: TestClient, request_id: object, actual: str) -> None:
    response = client.post("/feedback", json={"request_id": request_id, "actual": actual})
    assert response.status_code == 200, response.text


def test_feedback_grades_a_prediction(
    client: TestClient, trained: TrainResult, challenger: TrainResult
) -> None:
    prediction = _predict(client, VALID_FEATURES)
    assert prediction["prediction"] == "setosa"

    response = client.post(
        "/feedback", json={"request_id": prediction["request_id"], "actual": "setosa"}
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["request_id"] == prediction["request_id"]
    assert body["model_version"] == trained.model_version
    assert body["prediction"] == "setosa"
    assert body["actual"] == "setosa"
    assert body["is_correct"] is True
    assert body["challenger_version"] == challenger.model_version
    assert body["challenger_correct"] == (body["challenger_prediction"] == "setosa")
    assert body["feedback_at"]


def test_feedback_marks_wrong_prediction_incorrect(client: TestClient) -> None:
    prediction = _predict(client, VALID_FEATURES)
    body = client.post(
        "/feedback", json={"request_id": prediction["request_id"], "actual": "virginica"}
    ).json()
    assert body["is_correct"] is False


def test_feedback_validation(client: TestClient) -> None:
    prediction = _predict(client, VALID_FEATURES)

    unknown = client.post("/feedback", json={"request_id": "nope", "actual": "setosa"})
    assert unknown.status_code == 404

    bad_label = client.post(
        "/feedback", json={"request_id": prediction["request_id"], "actual": "rose"}
    )
    assert bad_label.status_code == 422
    assert "unknown label" in bad_label.json()["detail"]

    # An invalid-input request has no prediction to grade.
    failed = client.post("/predict", json={"features": {"nope": 1.0}})
    assert failed.status_code == 422
    summary = client.get("/metrics/summary", params={"window_minutes": 5}).json()
    assert summary["error_count"] == 1


def test_summary_and_metrics_report_accuracy(client: TestClient, trained: TrainResult) -> None:
    ids = [_predict(client, VALID_FEATURES)["request_id"] for _ in range(4)]
    virginica_id = _predict(client, VIRGINICA)["request_id"]

    for request_id in ids[:3]:
        _label(client, request_id, "setosa")
    # One deliberately wrong label and one unlabeled prediction.
    _label(client, ids[3], "versicolor")
    _label(client, virginica_id, "virginica")

    summary = client.get("/metrics/summary", params={"window_minutes": 5}).json()
    perf = summary["performance"]
    assert perf["labeled_count"] == 5
    assert perf["correct_count"] == 4
    assert perf["accuracy"] == 0.8
    assert perf["per_class_accuracy"]["setosa"] == 1.0
    assert perf["per_class_accuracy"]["versicolor"] == 0.0
    assert perf["per_class_accuracy"]["virginica"] == 1.0
    assert perf["challenger_labeled_count"] == 5
    assert 0.0 <= perf["challenger_accuracy"] <= 1.0

    exposition = client.get("/metrics").text
    version = trained.model_version
    assert (
        f'modelwatch_feedback_total{{model_name="{trained.model_name}",'
        f'model_version="{version}",outcome="correct"}} 4.0'
    ) in exposition
    assert (
        f'modelwatch_feedback_total{{model_name="{trained.model_name}",'
        f'model_version="{version}",outcome="incorrect"}} 1.0'
    ) in exposition
    assert "modelwatch_challenger_feedback_total{" in exposition


def test_relabel_overwrites_without_double_counting(
    client: TestClient, trained: TrainResult
) -> None:
    request_id = _predict(client, VALID_FEATURES)["request_id"]
    _label(client, request_id, "versicolor")
    _label(client, request_id, "setosa")

    perf = client.get("/metrics/summary", params={"window_minutes": 5}).json()["performance"]
    assert perf["labeled_count"] == 1
    assert perf["correct_count"] == 1  # latest label wins

    exposition = client.get("/metrics").text
    assert (
        f'modelwatch_feedback_total{{model_name="{trained.model_name}",'
        f'model_version="{trained.model_version}",outcome="incorrect"}} 1.0'
    ) in exposition
    assert (
        f'model_version="{trained.model_version}",outcome="correct"}} 0.0' in exposition
        or f'model_version="{trained.model_version}",outcome="correct"}}' not in exposition
    )


def test_summary_has_no_performance_block_without_feedback(client: TestClient) -> None:
    _predict(client, VALID_FEATURES)
    summary = client.get("/metrics/summary", params={"window_minutes": 5}).json()
    assert summary["performance"] is None
