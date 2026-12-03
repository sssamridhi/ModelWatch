"""Drift detection: baseline vs recent inputs, via the service and through the API."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
from fastapi.testclient import TestClient

from conftest import VALID_FEATURES
from modelwatch.config import Settings
from modelwatch.db.models import InferenceLog
from modelwatch.db.session import create_engine_from_url, make_session_factory
from modelwatch.registry import LoadedModel
from modelwatch.services.drift import DriftService, current_frame, evidently_feature_drift
from modelwatch.services.inference_log import InferenceLogStore
from modelwatch.services.metrics import Metrics
from modelwatch.training.data import FEATURE_NAMES, load_iris_frame
from modelwatch.training.train import TrainResult

SHIFTED = {
    "sepal_length": 5.1,
    "sepal_width": 3.5,
    "petal_length": 1.4 + 3.0,  # petals pushed far outside the training distribution
    "petal_width": 0.2 + 3.0,
}


def _noisy(features: dict[str, float], rng: np.random.Generator) -> dict[str, float]:
    return {k: float(max(0.0, v + rng.normal(0.0, 0.05))) for k, v in features.items()}


def test_no_drift_when_current_is_a_sample_of_reference() -> None:
    reference = load_iris_frame()
    current = reference.sample(60, random_state=1)
    results, snapshot = evidently_feature_drift(reference, current, FEATURE_NAMES)
    assert snapshot is not None
    assert [r.feature for r in results] == FEATURE_NAMES
    assert not any(r.drifted for r in results)
    assert all(0.0 <= r.drift_score <= 1.0 for r in results)


def test_drift_detected_on_shifted_petals() -> None:
    reference = load_iris_frame()
    current = reference.sample(60, random_state=2).copy()
    current["petal_length"] += 3.0
    current["petal_width"] += 3.0
    results, _ = evidently_feature_drift(reference, current, FEATURE_NAMES)
    by_name = {r.feature: r for r in results}
    assert by_name["petal_length"].drifted
    assert by_name["petal_width"].drifted
    assert not by_name["sepal_length"].drifted
    assert not by_name["sepal_width"].drifted
    assert by_name["petal_length"].current_mean > by_name["petal_length"].reference_mean + 2.5


def test_current_frame_uses_only_successful_rows() -> None:
    now = datetime.now(timezone.utc)
    rows = [
        InferenceLog(
            request_id="a",
            timestamp=now,
            model_name="m",
            model_version="1",
            input_features=dict(VALID_FEATURES),
            status="ok",
        ),
        InferenceLog(
            request_id="b",
            timestamp=now,
            model_name="m",
            model_version="1",
            input_features={"bogus": 1.0},
            status="error",
        ),
    ]
    frame = current_frame(rows, FEATURE_NAMES)
    assert list(frame.columns) == FEATURE_NAMES
    assert len(frame) == 1


def test_service_reports_no_baseline(settings: Settings) -> None:
    store = InferenceLogStore(make_session_factory(create_engine_from_url(settings.database_url)))
    service = DriftService(settings, store, Metrics())
    loaded = LoadedModel(
        model=None,
        name="m",
        version="1",
        alias=None,
        run_id="",
        source_uri="memory",
        flavor="sklearn",
        feature_names=FEATURE_NAMES,
        class_names=["a"],
        loaded_at=datetime.now(timezone.utc),
        baseline=None,
    )
    report = service.run(loaded)
    assert report.status == "no_baseline"
    assert report.features == []


def test_drift_endpoint_insufficient_data_then_detects_drift(
    client: TestClient, trained: TrainResult
) -> None:
    before = client.get("/drift", params={"window_minutes": 5})
    assert before.status_code == 200, before.text
    body = before.json()
    assert body["status"] == "insufficient_data"
    assert body["current_rows"] == 0
    assert body["reference_rows"] > 0
    assert body["model_version"] == trained.model_version

    rng = np.random.default_rng(0)
    for _ in range(25):
        response = client.post("/predict", json={"features": _noisy(SHIFTED, rng)})
        assert response.status_code == 200

    after = client.get("/drift", params={"window_minutes": 5})
    assert after.status_code == 200, after.text
    body = after.json()
    assert body["status"] == "drift_detected"
    assert body["current_rows"] == 25
    assert set(body["drifted_features"]) >= {"petal_length", "petal_width"}
    assert body["dataset_drift"] is True
    assert body["drift_share"] >= 0.5
    features = {f["feature"]: f for f in body["features"]}
    assert features["petal_length"]["stattest"] == "ks"
    assert features["petal_length"]["drifted"] is True

    exposition = client.get("/metrics").text
    assert 'modelwatch_feature_drifted{feature="petal_length"' in exposition
    assert "modelwatch_drift_share{" in exposition
    assert 'modelwatch_drift_runs_total{model_name="' in exposition


def test_drift_report_html_404_until_written(client: TestClient) -> None:
    response = client.get("/drift/report")
    assert response.status_code == 404


def test_drift_service_writes_html(client: TestClient, settings: Settings) -> None:
    state = client.app.state.modelwatch  # type: ignore[attr-defined]
    rng = np.random.default_rng(1)
    # Real Iris rows (not one repeated point) so the window matches the training distribution.
    sample = load_iris_frame().sample(settings.drift_min_rows + 10, random_state=3)
    for _, row in sample[FEATURE_NAMES].iterrows():
        payload = {"features": _noisy(row.to_dict(), rng)}
        assert client.post("/predict", json=payload).status_code == 200

    report = state.drift.run(state.loaded_model, window_minutes=5, save_html=True)
    assert report.status == "ok"
    assert state.drift.latest_report_path.exists()
    assert state.drift.latest_report_path.is_relative_to(settings.drift_report_dir)

    response = client.get("/drift/report")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
