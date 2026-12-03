"""Model lifecycle inside a running API: resolve champion and challenger, swap them in."""

from __future__ import annotations

import logging

from modelwatch.api.state import AppState
from modelwatch.registry import ModelLoadError, load_challenger, load_model
from modelwatch.services.predictor import Predictor

logger = logging.getLogger(__name__)


def load_models(state: AppState) -> None:
    """Resolve champion and challenger from the registry and swap them into the state.

    Used at startup and by POST /model/reload. A champion that fails to load leaves the
    API degraded (/health 503) rather than crashing; a missing challenger is normal.
    """
    settings = state.settings
    try:
        loaded = load_model(settings)
        state.loaded_model = loaded
        state.predictor = Predictor(loaded)
        state.model_error = None
    except ModelLoadError as exc:
        state.loaded_model = None
        state.predictor = None
        state.model_error = str(exc)
        logger.error("model not loaded: %s", exc)
    state.metrics.set_model(settings.model_name, state.loaded_model)

    challenger = load_challenger(settings)
    if (
        challenger is not None
        and state.loaded_model is not None
        and challenger.version == state.loaded_model.version
    ):
        logger.info("challenger alias points at the champion version; shadow scoring disabled")
        challenger = None
    state.challenger = challenger
    state.challenger_predictor = Predictor(challenger) if challenger is not None else None
    state.metrics.set_challenger(settings.model_name, challenger)
    logger.info(
        "models loaded: champion=%s challenger=%s",
        state.loaded_model.version if state.loaded_model else None,
        challenger.version if challenger else None,
    )
