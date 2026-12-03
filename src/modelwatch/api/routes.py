"""HTTP endpoints.

POST /predict          GET /health      GET /model        POST /model/reload
POST /feedback         GET /metrics     GET /metrics/summary
GET  /drift            GET /drift/report
"""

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
from modelwatch.api.lifecycle import load_models
from modelwatch.api.state import AppState
from modelwatch.config import Settings
from modelwatch.schemas import (
    ChallengerInfo,
    DriftReportResponse,
    ErrorResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    MetricsSummaryResponse,
    ModelInfoResponse,
    PredictRequest,
    PredictResponse,
    ReloadResponse,
    VersionChange,
)
from modelwatch.services.drift import DriftService
from modelwatch.services.inference_log import InferenceLogStore, InferenceRecord
from modelwatch.services.metrics import EXPOSITION_CONTENT_TYPE, Metrics
from modelwatch.services.predictor import InvalidInputError, PredictionResult, Predictor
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


# -- health / model -----------------------------------------------------------------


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
        challenger_loaded=state.challenger is not None,
        challenger_version=state.challenger.version if state.challenger else None,
        database_ok=database_ok,
        detail=detail,
    )


@router.get("/model", response_model=ModelInfoResponse, responses=_UNAVAILABLE)
def model_info(
    predictor: Predictor = Depends(get_predictor), state: AppState = Depends(get_state)
) -> ModelInfoResponse:
    loaded = predictor.loaded_model
    challenger = state.challenger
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
        challenger=(
            ChallengerInfo(
                version=challenger.version,
                alias=challenger.alias,
                run_id=challenger.run_id,
                source_uri=challenger.source_uri,
                loaded_at=challenger.loaded_at,
                training_params=challenger.training_params,
                training_metrics=challenger.training_metrics,
            )
            if challenger is not None
            else None
        ),
    )


@router.post("/model/reload", response_model=ReloadResponse)
def reload_models(state: AppState = Depends(get_state)) -> ReloadResponse:
    """Re-resolve the champion and challenger aliases from MLflow without a restart.

    This is how a promotion or rollback (an alias change in the registry) reaches a
    running API.
    """
    previous_champion = state.loaded_model.version if state.loaded_model else None
    previous_challenger = state.challenger.version if state.challenger else None
    load_models(state)
    champion = state.loaded_model.version if state.loaded_model else None
    challenger = state.challenger.version if state.challenger else None
    return ReloadResponse(
        champion=VersionChange(
            previous_version=previous_champion,
            version=champion,
            changed=previous_champion != champion,
        ),
        challenger=VersionChange(
            previous_version=previous_challenger,
            version=challenger,
            changed=previous_challenger != challenger,
        ),
        model_error=state.model_error,
    )


# -- predict ------------------------------------------------------------------------


def _shadow_score(
    state: AppState, features: dict[str, float], champion_result: PredictionResult
) -> dict[str, Any]:
    """Run the challenger on the same input. Failures are counted, never surfaced."""
    challenger = state.challenger
    predictor = state.challenger_predictor
    if challenger is None or predictor is None or state.loaded_model is None:
        return {}
    try:
        shadow = predictor.predict(features)
    except Exception:  # the challenger must never break the champion's response
        logger.exception("challenger %s failed to score", challenger.version)
        state.metrics.observe_shadow_error(challenger)
        return {}
    agreement = shadow.prediction == champion_result.prediction
    state.metrics.observe_shadow(state.loaded_model, challenger, shadow, agreement=agreement)
    return {
        "challenger_version": challenger.version,
        "challenger_prediction": shadow.prediction,
        "challenger_confidence": shadow.confidence,
        "challenger_latency_ms": shadow.latency_ms,
        "agreement": agreement,
    }


@router.post("/predict", response_model=PredictResponse, responses=_PREDICT_RESPONSES)
def predict(
    body: PredictRequest,
    predictor: Predictor = Depends(get_predictor),
    log_store: InferenceLogStore = Depends(get_log_store),
    metrics: Metrics = Depends(get_metrics),
    state: AppState = Depends(get_state),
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
    shadow = _shadow_score(state, result.input_features, result)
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
                **shadow,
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


# -- feedback -----------------------------------------------------------------------


@router.post(
    "/feedback",
    response_model=FeedbackResponse,
    responses={
        status.HTTP_404_NOT_FOUND: {"model": ErrorResponse},
        status.HTTP_422_UNPROCESSABLE_CONTENT: {"model": ErrorResponse},
    },
)
def feedback(
    body: FeedbackRequest,
    log_store: InferenceLogStore = Depends(get_log_store),
    metrics: Metrics = Depends(get_metrics),
    state: AppState = Depends(get_state),
) -> FeedbackResponse:
    """Attach the true label to a past prediction. Grades champion and challenger."""
    known_classes = state.loaded_model.class_names if state.loaded_model else None
    if known_classes is not None and body.actual not in known_classes:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=f"unknown label {body.actual!r}; expected one of {known_classes}",
        )

    existing = log_store.get(body.request_id)
    if existing is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"unknown request_id {body.request_id!r}"
        )
    if existing.status != "ok":
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="request produced no prediction; nothing to grade",
        )

    already_graded = existing.is_correct is not None
    row = log_store.record_feedback(body.request_id, body.actual)
    if row is None:  # raced with a delete; treat as unknown
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"unknown request_id {body.request_id!r}"
        )
    if not already_graded:  # re-labelling a request must not double count
        metrics.observe_feedback(
            row.model_name,
            row.model_version,
            row.is_correct,
            challenger_version=row.challenger_version,
            challenger_correct=row.challenger_correct,
        )
    assert row.feedback_at is not None
    return FeedbackResponse(
        request_id=row.request_id,
        model_version=row.model_version,
        prediction=row.prediction,
        actual=body.actual,
        is_correct=row.is_correct,
        challenger_version=row.challenger_version,
        challenger_prediction=row.challenger_prediction,
        challenger_correct=row.challenger_correct,
        feedback_at=row.feedback_at,
    )


# -- metrics ------------------------------------------------------------------------


@router.get(
    "/metrics",
    summary="Prometheus exposition",
    response_class=Response,
    responses={200: {"content": {EXPOSITION_CONTENT_TYPE: {}}}},
)
def prometheus_metrics(metrics: Metrics = Depends(get_metrics)) -> Response:
    return Response(content=metrics.render(), media_type=EXPOSITION_CONTENT_TYPE)


@router.get("/metrics/summary", response_model=MetricsSummaryResponse)
def metrics_summary(
    window_minutes: int | None = Query(
        default=None, ge=1, le=60 * 24 * 30, description="Look-back window in minutes."
    ),
    model_version: str | None = Query(
        default=None,
        description="Only rows served by this model version (compare before/after a swap).",
    ),
    log_store: InferenceLogStore = Depends(get_log_store),
    settings: Settings = Depends(get_settings_dep),
) -> MetricsSummaryResponse:
    window = window_minutes or settings.summary_window_minutes
    until = _utcnow()
    since = until - timedelta(minutes=window)
    rows = log_store.fetch_window(since, until, model_version=model_version)
    return compute_summary(rows, window_minutes=window, since=since, until=until)


# -- drift --------------------------------------------------------------------------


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
