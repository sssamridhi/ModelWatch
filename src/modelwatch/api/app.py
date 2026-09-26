"""FastAPI application factory. Startup loads the model and prepares the inference log store."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from modelwatch.api.routes import router
from modelwatch.api.state import AppState
from modelwatch.config import Settings, configure_logging, get_settings
from modelwatch.db.session import create_engine_from_url, init_db, make_session_factory
from modelwatch.registry import ModelLoadError, load_model
from modelwatch.services.inference_log import InferenceLogStore
from modelwatch.services.predictor import Predictor

logger = logging.getLogger(__name__)


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(resolved_settings.log_level)

        engine = create_engine_from_url(resolved_settings.database_url)
        init_db(engine)
        state = AppState(
            settings=resolved_settings,
            engine=engine,
            log_store=InferenceLogStore(make_session_factory(engine)),
        )

        try:
            state.loaded_model = load_model(resolved_settings)
            state.predictor = Predictor(state.loaded_model)
        except ModelLoadError as exc:
            # Start degraded rather than crash-loop; /health reports the reason.
            state.model_error = str(exc)
            logger.error("model not loaded: %s", exc)

        app.state.modelwatch = state
        try:
            yield
        finally:
            engine.dispose()

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description="ML observability platform: serving, versioning, inference logging, metrics.",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


# Entry point for `uvicorn modelwatch.api.app:app`.
app = create_app()
