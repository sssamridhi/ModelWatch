"""Typed HTTP schemas. Every request and response body on the API is one of these."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Status = Literal["ok", "error"]


class PredictRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "features": {
                        "sepal_length": 5.1,
                        "sepal_width": 3.5,
                        "petal_length": 1.4,
                        "petal_width": 0.2,
                    }
                }
            ]
        }
    )

    features: dict[str, float] = Field(
        ...,
        description="Feature name -> value. Must contain exactly the model's feature names.",
        min_length=1,
    )


class PredictResponse(BaseModel):
    request_id: str
    timestamp: datetime
    model_name: str
    model_version: str
    prediction: str
    confidence: float = Field(ge=0.0, le=1.0)
    probabilities: dict[str, float]
    latency_ms: float = Field(ge=0.0, description="Model inference time only, excluding I/O.")


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str
    model_version: str | None
    challenger_loaded: bool = False
    challenger_version: str | None = None
    database_ok: bool
    detail: str | None = None


class ChallengerInfo(BaseModel):
    version: str
    alias: str | None
    run_id: str
    source_uri: str
    loaded_at: datetime
    training_params: dict[str, str]
    training_metrics: dict[str, float]


class ModelInfoResponse(BaseModel):
    name: str
    version: str
    alias: str | None
    run_id: str
    source_uri: str
    flavor: str
    feature_names: list[str]
    class_names: list[str]
    loaded_at: datetime
    training_params: dict[str, str]
    training_metrics: dict[str, float]
    challenger: ChallengerInfo | None = Field(
        default=None, description="Shadow-scoring version, if a challenger alias resolves."
    )


class VersionChange(BaseModel):
    previous_version: str | None
    version: str | None
    changed: bool


class ReloadResponse(BaseModel):
    champion: VersionChange
    challenger: VersionChange
    model_error: str | None = None


class LatencyStats(BaseModel):
    p50: float | None = None
    p95: float | None = None
    p99: float | None = None
    mean: float | None = None
    max: float | None = None


class FeedbackRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=64)
    actual: str = Field(min_length=1, max_length=64, description="The true class label.")


class FeedbackResponse(BaseModel):
    request_id: str
    model_version: str
    prediction: str | None
    actual: str
    is_correct: bool | None
    challenger_version: str | None = None
    challenger_prediction: str | None = None
    challenger_correct: bool | None = None
    feedback_at: datetime


class PerformanceSummary(BaseModel):
    labeled_count: int
    correct_count: int
    accuracy: float | None
    per_class_accuracy: dict[str, float | None]
    challenger_labeled_count: int
    challenger_correct_count: int
    challenger_accuracy: float | None


class ChallengerSummary(BaseModel):
    versions: dict[str, int] = Field(description="Challenger version -> shadow-scored requests.")
    shadow_count: int
    agreement_count: int
    agreement_rate: float | None
    latency_ms: LatencyStats
    prediction_distribution: dict[str, int]
    mean_confidence: float | None


class MetricsSummaryResponse(BaseModel):
    window_minutes: int
    since: datetime
    until: datetime
    inference_count: int
    success_count: int
    error_count: int
    error_rate: float
    latency_ms: LatencyStats
    prediction_distribution: dict[str, int]
    mean_confidence: float | None
    model_versions: dict[str, int] = Field(description="Model version -> request count.")
    errors_by_type: dict[str, int]
    challenger: ChallengerSummary | None = Field(
        default=None, description="Present when any request in the window was shadow-scored."
    )
    performance: PerformanceSummary | None = Field(
        default=None, description="Present when any request in the window received feedback."
    )


class FeatureDrift(BaseModel):
    feature: str
    drift_score: float = Field(description="Statistic from the chosen test; see `stattest`.")
    stattest: str
    threshold: float
    drifted: bool
    reference_mean: float
    current_mean: float


DriftStatus = Literal["ok", "drift_detected", "insufficient_data", "no_baseline"]


class DriftReportResponse(BaseModel):
    status: DriftStatus
    computed_at: datetime
    model_name: str
    model_version: str
    window_minutes: int
    since: datetime
    until: datetime
    reference_rows: int
    current_rows: int
    min_rows_required: int
    dataset_drift: bool
    drift_share: float = Field(ge=0.0, le=1.0, description="Share of features that drifted.")
    drifted_features: list[str]
    features: list[FeatureDrift]
    detail: str | None = None


class ErrorResponse(BaseModel):
    detail: str
