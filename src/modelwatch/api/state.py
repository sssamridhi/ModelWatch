"""Process-wide application state, built once in the lifespan and read by every request."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import Engine

from modelwatch.config import Settings
from modelwatch.registry import LoadedModel
from modelwatch.services.drift import DriftService
from modelwatch.services.inference_log import InferenceLogStore
from modelwatch.services.metrics import Metrics
from modelwatch.services.predictor import Predictor


@dataclass
class AppState:
    settings: Settings
    engine: Engine
    log_store: InferenceLogStore
    metrics: Metrics
    drift: DriftService
    loaded_model: LoadedModel | None = None
    predictor: Predictor | None = None
    model_error: str | None = None
    challenger: LoadedModel | None = None
    challenger_predictor: Predictor | None = None
