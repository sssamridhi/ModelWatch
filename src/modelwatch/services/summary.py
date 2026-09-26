"""Aggregate inference logs over a time window into a MetricsSummaryResponse."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from datetime import datetime

import numpy as np

from modelwatch.db.models import InferenceLog
from modelwatch.schemas import LatencyStats, MetricsSummaryResponse


def latency_stats(latencies_ms: Sequence[float]) -> LatencyStats:
    if not latencies_ms:
        return LatencyStats()
    arr = np.asarray(latencies_ms, dtype=float)
    p50, p95, p99 = np.percentile(arr, [50, 95, 99])
    return LatencyStats(
        p50=float(p50),
        p95=float(p95),
        p99=float(p99),
        mean=float(arr.mean()),
        max=float(arr.max()),
    )


def compute_summary(
    rows: Sequence[InferenceLog],
    *,
    window_minutes: int,
    since: datetime,
    until: datetime,
) -> MetricsSummaryResponse:
    total = len(rows)
    ok_rows = [r for r in rows if r.status == "ok"]
    error_rows = [r for r in rows if r.status != "ok"]

    latencies = [r.latency_ms for r in ok_rows if r.latency_ms is not None]
    confidences = [r.confidence for r in ok_rows if r.confidence is not None]

    prediction_distribution = Counter(r.prediction for r in ok_rows if r.prediction is not None)
    model_versions = Counter(r.model_version for r in rows)
    errors_by_type = Counter((r.error_type or "unknown") for r in error_rows)

    return MetricsSummaryResponse(
        window_minutes=window_minutes,
        since=since,
        until=until,
        inference_count=total,
        success_count=len(ok_rows),
        error_count=len(error_rows),
        error_rate=(len(error_rows) / total) if total else 0.0,
        latency_ms=latency_stats(latencies),
        prediction_distribution=dict(sorted(prediction_distribution.items())),
        mean_confidence=(float(np.mean(confidences)) if confidences else None),
        model_versions=dict(sorted(model_versions.items())),
        errors_by_type=dict(sorted(errors_by_type.items())),
    )
