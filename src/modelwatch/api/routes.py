"""HTTP endpoints: POST /predict, GET /health, GET /model, GET /metrics, GET /metrics/summary."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Any
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from fastapi.responses import FileResponse

from modelwatch.api.deps import (
    get_drift_service,
    get_log_store,
    get_metrics,
    get_predictor,
    get_settings_dep,
    get_state,
)
from modelwatch.api.state import AppState
from modelwatch.config import Settings
from modelwatch.schemas import (
    DriftReportResponse,
    ErrorResponse,
    HealthResponse,
    MetricsSummaryResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
)
from modelwatch.services.drift import DriftService
from modelwatch.services.inference_log import InferenceLogStore, InferenceRecord
from modelwatch.services.metrics import EXPOSITION_CONTENT_TYPE, Metrics
from modelwatch.services.predictor import InvalidInputError, Predictor
from modelwatch.services.summary import compute_summary

logger = logging.getLogger(__name__)

router = APIRouter()

_UNAVAILABLE: dict[int | str, dict[str, Any]] = {
    status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse}
}
_PREDICT_RESPONSES: dict[int | str, dict[str, Any]] = {
    **_UNAVAILABLE,
    status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
}


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


@router.get("/health", response_model=HealthResponse, responses=_UNAVAILABLE)
def health(response: Response, state: AppState = Depends(get_state)) -> HealthResponse:
    database_ok = state.log_store.ping()
    model_loaded = state.predictor is not None
    healthy = database_ok and model_loaded

    if not healthy:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    detail = None
    if not model_loaded:
        detail = state.model_error
    elif not database_ok:
        detail = "inference log store unreachable"

    return HealthResponse(
        status="ok" if healthy else "degraded",
        model_loaded=model_loaded,
        model_name=state.settings.model_name,
        model_version=state.loaded_model.version if state.loaded_model else None,
        database_ok=database_ok,
        detail=detail,
    )


@router.get("/model", response_model=ModelInfoResponse, responses=_UNAVAILABLE)
def model_info(predictor: Predictor = Depends(get_predictor)) -> ModelInfoResponse:
    loaded = predictor.loaded_model
    return ModelInfoResponse(
        name=loaded.name,
        version=loaded.version,
        alias=loaded.alias,
        run_id=loaded.run_id,
        source_uri=loaded.source_uri,
        flavor=loaded.flavor,
        feature_names=loaded.feature_names,
        class_names=loaded.class_names,
        loaded_at=loaded.loaded_at,
        training_params=loaded.training_params,
        training_metrics=loaded.training_metrics,
    )


@router.post("/predict", response_model=PredictResponse, responses=_PREDICT_RESPONSES)
def predict(
    body: PredictRequest,
    predictor: Predictor = Depends(get_predictor),
    log_store: InferenceLogStore = Depends(get_log_store),
    metrics: Metrics = Depends(get_metrics),
) -> PredictResponse:
    request_id = uuid4().hex
    timestamp = _utcnow()
    loaded = predictor.loaded_model

    try:
        result = predictor.predict(body.features)
    except InvalidInputError as exc:
        metrics.observe_inference_error(loaded, "invalid_input")
        metrics.observe_log_write(
            log_store.write(
                InferenceRecord(
                    request_id=request_id,
                    timestamp=timestamp,
                    model_name=loaded.name,
                    model_version=loaded.version,
                    input_features=dict(body.features),
                    status="error",
                    error_type="invalid_input",
                    error_message=str(exc),
                )
            )
        )
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT, detail=str(exc)
        ) from exc
    except Exception as exc:  # any inference failure must be recorded, whatever its type
        logger.exception("inference failed for request %s", request_id)
        metrics.observe_inference_error(loaded, "error")
        metrics.observe_log_write(
            log_store.write(
                InferenceRecord(
                    request_id=request_id,
                    timestamp=timestamp,
                    model_name=loaded.name,
                    model_version=loaded.version,
                    input_features=dict(body.features),
                    status="error",
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
            )
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail="inference failed"
        ) from exc

    metrics.observe_prediction(loaded, result)
    metrics.observe_log_write(
        log_store.write(
            InferenceRecord(
                request_id=request_id,
                timestamp=timestamp,
                model_name=loaded.name,
                model_version=loaded.version,
                input_features=result.input_features,
                input_stats=result.input_stats,
                latency_ms=result.latency_ms,
                prediction=result.prediction,
                confidence=result.confidence,
                probabilities=result.probabilities,
                status="ok",
            )
        )
    )

    return PredictResponse(
        request_id=request_id,
        timestamp=timestamp,
        model_name=loaded.name,
        model_version=loaded.version,
        prediction=result.prediction,
        confidence=result.confidence,
        probabilities=result.probabilities,
        latency_ms=result.latency_ms,
    )


@router.get(
    "/metrics",
    summary="Prometheus exposition",
    response_class=Response,
    responses={200: {"content": {EXPOSITION_CONTENT_TYPE: {}}}},
)
def prometheus_metrics(metrics: Metrics = Depends(get_metrics)) -> Response:
    return Response(content=metrics.render(), media_type=EXPOSITION_CONTENT_TYPE)


@router.get("/drift", response_model=DriftReportResponse, responses=_UNAVAILABLE)
def drift(
    window_minutes: int | None = Query(
        default=None, ge=1, le=60 * 24 * 30, description="Look-back window in minutes."
    ),
    predictor: Predictor = Depends(get_predictor),
    drift_service: DriftService = Depends(get_drift_service),
) -> DriftReportResponse:
    """Compare recent inputs against the served model's training baseline (on demand)."""
    return drift_service.run(predictor.loaded_model, window_minutes=window_minutes)


@router.get(
    "/drift/report",
    summary="Latest Evidently HTML report",
    response_class=FileResponse,
    responses={404: {"model": ErrorResponse}},
)
def drift_report(drift_service: DriftService = Depends(get_drift_service)) -> FileResponse:
    path = drift_service.latest_report_path
    if not path.exists():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="no drift report written yet; the scheduled job writes one each interval",
        )
    return FileResponse(path, media_type="text/html")


@router.get("/metrics/summary", response_model=MetricsSummaryResponse)
def metrics_summary(
    window_minutes: int | None = Query(
        default=None, ge=1, le=60 * 24 * 30, description="Look-back window in minutes."
    ),
    log_store: InferenceLogStore = Depends(get_log_store),
    settings: Settings = Depends(get_settings_dep),
) -> MetricsSummaryResponse:
    window = window_minutes or settings.summary_window_minutes
    until = _utcnow()
    since = until - timedelta(minutes=window)
    rows = log_store.fetch_window(since, until)
    return compute_summary(rows, window_minutes=window, since=since, until=until)
