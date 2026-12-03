"""Request-scoped accessors for application state."""

from __future__ import annotations

from fastapi import HTTPException, Request, status

from modelwatch.api.state import AppState
from modelwatch.config import Settings
from modelwatch.services.drift import DriftService
from modelwatch.services.inference_log import InferenceLogStore
from modelwatch.services.metrics import Metrics
from modelwatch.services.predictor import Predictor


def get_state(request: Request) -> AppState:
    state: AppState = request.app.state.modelwatch
    return state


def get_settings_dep(request: Request) -> Settings:
    return get_state(request).settings


def get_log_store(request: Request) -> InferenceLogStore:
    return get_state(request).log_store


def get_metrics(request: Request) -> Metrics:
    return get_state(request).metrics


def get_drift_service(request: Request) -> DriftService:
    return get_state(request).drift


def get_predictor(request: Request) -> Predictor:
    state = get_state(request)
    if state.predictor is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"model not loaded: {state.model_error or 'unknown error'}",
        )
    return state.predictor
