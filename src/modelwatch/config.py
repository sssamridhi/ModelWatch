"""Runtime configuration. Every knob is an environment variable (see .env.example)."""

from __future__ import annotations

import logging
import sys
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict

from modelwatch import __version__


class Settings(BaseSettings):
    """Process-wide settings, read once from the environment / .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        protected_namespaces=(),
    )

    app_name: str = "ModelWatch"
    app_version: str = __version__
    log_level: str = "INFO"

    # MLflow tracking server + model registry.
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"
    mlflow_experiment: str = "modelwatch"

    # Which registered model the API serves. The alias is resolved at startup;
    # set MODEL_VERSION to pin an explicit version instead.
    model_name: str = "modelwatch-iris-classifier"
    model_alias: str = "champion"
    model_version: str | None = None

    # Optional challenger: shadow-scores every request, never answers the client.
    challenger_alias: str = "challenger"
    shadow_enabled: bool = True

    # Inference log store (SQLAlchemy URL). SQLite for dev, PostgreSQL in Compose.
    database_url: str = "sqlite:///modelwatch.db"

    # Default look-back window for GET /metrics/summary.
    summary_window_minutes: int = 60

    # Drift detection: recent inference inputs vs the baseline logged with the model.
    drift_window_minutes: int = 60
    drift_min_rows: int = 20  # below this, a drift report is "insufficient_data"
    drift_interval_seconds: int = 300  # scheduled drift job period; 0 disables it
    drift_report_dir: str = "reports/drift"  # where scheduled HTML reports are written


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def configure_stdio() -> None:
    """Force UTF-8 on stdout/stderr.

    MLflow writes emoji to stdout when it talks to an HTTP tracking server; on a Windows
    console with a cp1252 code page that raises UnicodeEncodeError inside `end_run`.
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8", errors="replace")


def configure_logging(level: str) -> None:
    configure_stdio()
    logging.basicConfig(
        level=level.upper(),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    # MLflow, SQLAlchemy and httpx are chatty at INFO.
    logging.getLogger("mlflow").setLevel(logging.WARNING)
    logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
    logging.getLogger("httpx").setLevel(logging.WARNING)
