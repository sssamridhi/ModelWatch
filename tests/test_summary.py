"""Unit tests for the metrics summary aggregation."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from modelwatch.db.models import InferenceLog
from modelwatch.services.summary import compute_summary, latency_stats


def _row(
    *,
    prediction: str | None,
    latency_ms: float | None,
    status: str = "ok",
    confidence: float | None = 0.9,
    version: str = "1",
    error_type: str | None = None,
) -> InferenceLog:
    return InferenceLog(
        request_id=f"r{id(object())}",
        timestamp=datetime.now(timezone.utc),
        model_name="m",
        model_version=version,
        latency_ms=latency_ms,
        input_features={},
        prediction=prediction,
        confidence=confidence,
        status=status,
        error_type=error_type,
    )


def test_latency_stats_empty() -> None:
    stats = latency_stats([])
    assert stats.p50 is None and stats.p95 is None and stats.max is None


def test_latency_stats_values() -> None:
    stats = latency_stats([1.0, 2.0, 3.0, 4.0, 100.0])
    assert stats.p50 == pytest.approx(3.0)
    assert stats.max == 100.0
    assert stats.mean == pytest.approx(22.0)
    assert stats.p95 is not None and stats.p95 > stats.p50


def test_compute_summary_counts_and_distribution() -> None:
    rows = [
        _row(prediction="setosa", latency_ms=1.0),
        _row(prediction="setosa", latency_ms=2.0, confidence=0.7),
        _row(prediction="virginica", latency_ms=3.0, version="2"),
        _row(
            prediction=None,
            latency_ms=None,
            status="error",
            confidence=None,
            error_type="invalid_input",
        ),
    ]
    until = datetime.now(timezone.utc)
    since = until - timedelta(minutes=5)
    summary = compute_summary(rows, window_minutes=5, since=since, until=until)

    assert summary.inference_count == 4
    assert summary.success_count == 3
    assert summary.error_count == 1
    assert summary.error_rate == pytest.approx(0.25)
    assert summary.prediction_distribution == {"setosa": 2, "virginica": 1}
    assert summary.model_versions == {"1": 3, "2": 1}
    assert summary.errors_by_type == {"invalid_input": 1}
    assert summary.mean_confidence == pytest.approx((0.9 + 0.7 + 0.9) / 3)
    assert summary.latency_ms.max == 3.0


def test_compute_summary_empty_window() -> None:
    until = datetime.now(timezone.utc)
    summary = compute_summary([], window_minutes=1, since=until, until=until)
    assert summary.inference_count == 0
    assert summary.error_rate == 0.0
    assert summary.mean_confidence is None
    assert summary.prediction_distribution == {}
