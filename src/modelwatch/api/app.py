"""FastAPI application factory. Startup loads the model and prepares the inference log store."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from time import perf_counter

from fastapi import FastAPI, Request, Response
from starlette.middleware.base import RequestResponseEndpoint
from starlette.routing import Match

from modelwatch.api.routes import router
from modelwatch.api.state import AppState
from modelwatch.config import Settings, configure_logging, get_settings
from modelwatch.db.session import create_engine_from_url, init_db, make_session_factory
from modelwatch.registry import ModelLoadError, load_model
from modelwatch.services.drift import DriftService
from modelwatch.services.inference_log import InferenceLogStore
from modelwatch.services.metrics import Metrics
from modelwatch.services.predictor import Predictor

logger = logging.getLogger(__name__)

METRICS_PATH = "/metrics"


async def _drift_loop(state: AppState) -> None:
    """Scheduled drift job: every `drift_interval_seconds`, compute drift and write the report."""
    interval = state.settings.drift_interval_seconds
    if interval <= 0:
        return
    while True:
        await asyncio.sleep(interval)
        loaded = state.loaded_model
        if loaded is None:
            continue
        try:
            await asyncio.to_thread(state.drift.run, loaded, save_html=True)
        except Exception:  # keep the scheduler alive whatever the computation did
            logger.exception("scheduled drift run failed")


def _route_template(request: Request) -> str:
    """The matched route's path template (e.g. /predict), never the raw URL: bounded cardinality."""
    route = request.scope.get("route")
    path = getattr(route, "path", None)
    if isinstance(path, str):
        return path
    for candidate in request.app.router.routes:
        match, _ = candidate.matches(request.scope)
        if match == Match.FULL:
            template = getattr(candidate, "path", None)
            return template if isinstance(template, str) else "unmatched"
    return "unmatched"


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(resolved_settings.log_level)

        engine = create_engine_from_url(resolved_settings.database_url)
        init_db(engine)
        log_store = InferenceLogStore(make_session_factory(engine))
        metrics = Metrics()
        state = AppState(
            settings=resolved_settings,
            engine=engine,
            log_store=log_store,
            metrics=metrics,
            drift=DriftService(resolved_settings, log_store, metrics),
        )

        try:
            state.loaded_model = load_model(resolved_settings)
            state.predictor = Predictor(state.loaded_model)
        except ModelLoadError as exc:
            # Start degraded rather than crash-loop; /health reports the reason.
            state.model_error = str(exc)
            logger.error("model not loaded: %s", exc)
        state.metrics.set_model(resolved_settings.model_name, state.loaded_model)

        app.state.modelwatch = state
        drift_task = asyncio.create_task(_drift_loop(state))
        try:
            yield
        finally:
            drift_task.cancel()
            with suppress(asyncio.CancelledError):
                await drift_task
            engine.dispose()

    app = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description="ML observability platform: serving, versioning, inference logging, metrics.",
        lifespan=lifespan,
    )
    app.include_router(router)

    @app.middleware("http")
    async def http_metrics(request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.url.path == METRICS_PATH:
            return await call_next(request)
        start = perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            state: AppState | None = getattr(request.app.state, "modelwatch", None)
            if state is not None:
                state.metrics.observe_http(
                    request.method, _route_template(request), status_code, perf_counter() - start
                )

    return app


# Entry point for `uvicorn modelwatch.api.app:app`.
app = create_app()
