"""Resolve and load a model version from the MLflow Model Registry.

This is the only place the API talks to MLflow. Serving code never sees file paths:
it asks for `models:/<name>@<alias>` (or an explicit version) and gets a LoadedModel back.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import mlflow
import mlflow.artifacts
import mlflow.sklearn
import pandas as pd
from mlflow.entities.model_registry import ModelVersion
from mlflow.exceptions import MlflowException
from mlflow.models import Model
from mlflow.tracking import MlflowClient

from modelwatch.config import Settings

logger = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """The requested model version could not be resolved or loaded."""


@dataclass(frozen=True)
class LoadedModel:
    model: Any  # fitted sklearn estimator / pipeline
    name: str
    version: str
    alias: str | None
    run_id: str
    source_uri: str
    flavor: str
    feature_names: list[str]
    class_names: list[str]
    loaded_at: datetime
    training_params: dict[str, str] = field(default_factory=dict)
    training_metrics: dict[str, float] = field(default_factory=dict)
    # Training frame logged with the run (features + target); the drift reference.
    baseline: pd.DataFrame | None = field(default=None, repr=False, compare=False)


BASELINE_ARTIFACT_PATH = "baseline/reference.csv"


def load_baseline(client: MlflowClient, run_id: str) -> pd.DataFrame | None:
    """Download the baseline CSV logged by training, or None if the run has none."""
    if not run_id:
        return None
    try:
        local_path = mlflow.artifacts.download_artifacts(
            run_id=run_id,
            artifact_path=BASELINE_ARTIFACT_PATH,
            tracking_uri=client.tracking_uri,
        )
        return pd.read_csv(local_path)
    except (MlflowException, OSError, ValueError) as exc:
        logger.warning("no baseline for run %s: %s", run_id, exc)
        return None


def resolve_model_version(
    client: MlflowClient, name: str, *, alias: str, version: str | None
) -> ModelVersion:
    """Explicit version wins; otherwise follow the alias."""
    if version:
        return client.get_model_version(name, version)
    return client.get_model_version_by_alias(name, alias)


def _feature_names_from(model_meta: Model, sk_model: Any) -> list[str]:
    signature = model_meta.signature
    if signature is not None and signature.inputs is not None:
        names = signature.inputs.input_names()
        if names:
            return [str(n) for n in names]
    if hasattr(sk_model, "feature_names_in_"):
        return [str(n) for n in sk_model.feature_names_in_]
    raise ModelLoadError("model has no input signature and no feature_names_in_")


@dataclass(frozen=True)
class _Artifacts:
    model: Any
    meta: Model
    baseline: pd.DataFrame | None


_ARTIFACT_CACHE: dict[tuple[str, str, str], _Artifacts] = {}
_ARTIFACT_CACHE_MAX = 8


def _load_artifacts(client: MlflowClient, name: str, version: str, run_id: str) -> _Artifacts:
    """Download and deserialise one model version. Cached: registry versions are immutable."""
    key = (client.tracking_uri, name, version)
    cached = _ARTIFACT_CACHE.get(key)
    if cached is not None:
        return cached

    source_uri = f"models:/{name}/{version}"
    try:
        sk_model = mlflow.sklearn.load_model(source_uri)
        model_meta = Model.load(source_uri)
    except (MlflowException, OSError) as exc:
        raise ModelLoadError(f"could not load {source_uri}: {exc}") from exc
    if not hasattr(sk_model, "predict_proba"):
        raise ModelLoadError(f"{source_uri} does not expose predict_proba")

    artifacts = _Artifacts(sk_model, model_meta, load_baseline(client, run_id))
    if len(_ARTIFACT_CACHE) >= _ARTIFACT_CACHE_MAX:
        _ARTIFACT_CACHE.pop(next(iter(_ARTIFACT_CACHE)))
    _ARTIFACT_CACHE[key] = artifacts
    return artifacts


def load_model(settings: Settings) -> LoadedModel:
    """The champion: the version the API answers with."""
    return load_model_version(settings, alias=settings.model_alias, version=settings.model_version)


def load_challenger(settings: Settings) -> LoadedModel | None:
    """The optional challenger. Missing alias is normal and returns None."""
    if not settings.shadow_enabled:
        return None
    try:
        return load_model_version(settings, alias=settings.challenger_alias, version=None)
    except ModelLoadError as exc:
        logger.info("no challenger loaded: %s", exc)
        return None


def load_model_version(settings: Settings, *, alias: str, version: str | None) -> LoadedModel:
    mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
    client = MlflowClient(tracking_uri=settings.mlflow_tracking_uri)

    try:
        mv = resolve_model_version(client, settings.model_name, alias=alias, version=version)
    except MlflowException as exc:
        target = version or f"@{alias}"
        raise ModelLoadError(
            f"could not resolve model {settings.model_name!r} {target}: {exc.message}"
        ) from exc

    source_uri = f"models:/{settings.model_name}/{mv.version}"
    artifacts = _load_artifacts(client, settings.model_name, str(mv.version), mv.run_id or "")
    sk_model, model_meta = artifacts.model, artifacts.meta

    training_params: dict[str, str] = {}
    training_metrics: dict[str, float] = {}
    if mv.run_id:
        try:
            run = client.get_run(mv.run_id)
            training_params = dict(run.data.params)
            training_metrics = {k: float(v) for k, v in run.data.metrics.items()}
        except MlflowException:
            logger.warning("run %s for model version %s not found", mv.run_id, mv.version)

    loaded = LoadedModel(
        model=sk_model,
        name=settings.model_name,
        version=str(mv.version),
        alias=None if version else alias,
        run_id=mv.run_id or "",
        source_uri=source_uri,
        flavor="sklearn",
        feature_names=_feature_names_from(model_meta, sk_model),
        class_names=[str(c) for c in sk_model.classes_],
        loaded_at=datetime.now(timezone.utc),
        training_params=training_params,
        training_metrics=training_metrics,
        baseline=artifacts.baseline,
    )
    logger.info(
        "loaded model %s version %s (run %s) with features %s",
        loaded.name,
        loaded.version,
        loaded.run_id,
        loaded.feature_names,
    )
    return loaded
