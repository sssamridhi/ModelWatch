"""Train, evaluate, log to MLflow, register, and alias a classifier.

Usage:
    python -m modelwatch.training.train [--seed 42] [--C 1.0] [--alias champion]

Everything is seeded and parameterised so two runs with the same arguments produce the
same model and the same metrics.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import sklearn
from mlflow.models import infer_signature
from mlflow.tracking import MlflowClient
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from modelwatch.config import Settings, configure_logging, get_settings
from modelwatch.training.data import DATASET_NAME, DatasetSplit, load_dataset

logger = logging.getLogger(__name__)

MODEL_ARTIFACT_NAME = "model"
BASELINE_ARTIFACT_PATH = "baseline/reference.csv"


@dataclass(frozen=True)
class TrainConfig:
    tracking_uri: str
    experiment: str
    model_name: str
    alias: str | None = "champion"
    seed: int = 42
    test_size: float = 0.25
    c: float = 1.0
    max_iter: int = 500
    label_noise: float = 0.0  # share of training labels to corrupt (rollback rehearsal only)
    artifact_location: str | None = None  # experiment artifact root (tests point this at tmp)

    @classmethod
    def from_settings(cls, settings: Settings, **overrides: Any) -> TrainConfig:
        base: dict[str, Any] = {
            "tracking_uri": settings.mlflow_tracking_uri,
            "experiment": settings.mlflow_experiment,
            "model_name": settings.model_name,
            "alias": settings.model_alias,
        }
        base.update(overrides)
        return cls(**base)


@dataclass(frozen=True)
class TrainResult:
    run_id: str
    model_name: str
    model_version: str
    alias: str | None
    metrics: dict[str, float]


def model_requirements() -> list[str]:
    """The runtime the logged model needs, pinned to what trained it."""
    return [
        f"scikit-learn=={sklearn.__version__}",
        f"pandas=={pd.__version__}",
        f"numpy=={np.__version__}",
    ]


def build_pipeline(config: TrainConfig) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                LogisticRegression(C=config.c, max_iter=config.max_iter, random_state=config.seed),
            ),
        ]
    )


def evaluate(pipeline: Pipeline, data: DatasetSplit) -> dict[str, float]:
    y_pred = pipeline.predict(data.x_test)
    y_proba = pipeline.predict_proba(data.x_test)
    return {
        "accuracy": float(accuracy_score(data.y_test, y_pred)),
        "f1_macro": float(f1_score(data.y_test, y_pred, average="macro")),
        "log_loss": float(log_loss(data.y_test, y_proba, labels=list(pipeline.classes_))),
    }


def _ensure_experiment(client: MlflowClient, config: TrainConfig) -> str:
    experiment = client.get_experiment_by_name(config.experiment)
    if experiment is not None:
        return str(experiment.experiment_id)
    return str(
        client.create_experiment(config.experiment, artifact_location=config.artifact_location)
    )


def corrupt_labels(y: pd.Series, share: float, class_names: Sequence[str], seed: int) -> pd.Series:
    """Shift a seeded `share` of labels to the next class (cyclically).

    Used to train a deliberately degraded model for rollback rehearsals: the model keeps the
    same features and classes, so it loads and serves normally, but learns the wrong mapping.
    Shifting (rather than random noise) makes the damage monotonic in `share`: above 0.5 the
    wrong label is the majority for every class and accuracy collapses.
    """
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"label_noise must be within [0, 1], got {share}")
    if share == 0.0:
        return y
    rng = np.random.default_rng(seed)
    classes = list(class_names)
    corrupted = y.copy()
    n = round(len(y) * share)
    for pos in rng.choice(len(y), size=n, replace=False):
        current = classes.index(str(corrupted.iloc[pos]))
        corrupted.iloc[pos] = classes[(current + 1) % len(classes)]
    return corrupted


def train(config: TrainConfig) -> TrainResult:
    mlflow.set_tracking_uri(config.tracking_uri)
    client = MlflowClient(tracking_uri=config.tracking_uri)
    experiment_id = _ensure_experiment(client, config)

    data = load_dataset(test_size=config.test_size, seed=config.seed)
    y_train = corrupt_labels(data.y_train, config.label_noise, data.class_names, config.seed)
    pipeline = build_pipeline(config)

    with mlflow.start_run(experiment_id=experiment_id) as run:
        mlflow.log_params(
            {
                "model_type": "LogisticRegression",
                "scaler": "StandardScaler",
                "C": config.c,
                "max_iter": config.max_iter,
                "seed": config.seed,
                "test_size": config.test_size,
                "label_noise": config.label_noise,
                "n_train": len(data.x_train),
                "n_test": len(data.x_test),
                "n_features": len(data.feature_names),
            }
        )
        mlflow.set_tags(
            {
                "dataset": DATASET_NAME,
                "feature_names": json.dumps(data.feature_names),
                "class_names": json.dumps(data.class_names),
                "project": "modelwatch",
            }
        )

        pipeline.fit(data.x_train, y_train)
        metrics = evaluate(pipeline, data)
        mlflow.log_metrics(metrics)

        signature = infer_signature(data.x_train, pipeline.predict(data.x_train))
        model_info = mlflow.sklearn.log_model(
            pipeline,
            name=MODEL_ARTIFACT_NAME,
            signature=signature,
            input_example=data.x_train.head(3),
            registered_model_name=config.model_name,
            # Explicit pins: reproducible environment, and skips MLflow's slow
            # subprocess-based requirement inference.
            pip_requirements=model_requirements(),
        )
        # Reference distribution for drift detection (M3).
        mlflow.log_text(data.train_frame.to_csv(index=False), BASELINE_ARTIFACT_PATH)

        version = model_info.registered_model_version
        if version is None:  # pragma: no cover - defensive; registration is requested above
            raise RuntimeError("model was logged but not registered")
        version_str = str(version)

        if config.alias:
            client.set_registered_model_alias(config.model_name, config.alias, version_str)
        client.set_model_version_tag(config.model_name, version_str, "dataset", DATASET_NAME)

    result = TrainResult(
        run_id=run.info.run_id,
        model_name=config.model_name,
        model_version=version_str,
        alias=config.alias,
        metrics=metrics,
    )
    logger.info(
        "registered %s version %s (alias=%s) run=%s metrics=%s",
        result.model_name,
        result.model_version,
        result.alias,
        result.run_id,
        json.dumps(result.metrics),
    )
    return result


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and register the ModelWatch classifier.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--C", dest="c", type=float, default=1.0, help="Inverse regularisation.")
    parser.add_argument("--max-iter", type=int, default=500)
    parser.add_argument(
        "--label-noise",
        type=float,
        default=0.0,
        help="Corrupt this share of training labels to produce a degraded model (0-1).",
    )
    parser.add_argument("--alias", default=None, help="Alias to assign (default: MODEL_ALIAS).")
    parser.add_argument("--no-alias", action="store_true", help="Register without aliasing.")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    settings = get_settings()
    configure_logging(settings.log_level)
    args = parse_args(argv)

    alias: str | None = args.alias or settings.model_alias
    if args.no_alias:
        alias = None

    config = TrainConfig.from_settings(
        settings,
        alias=alias,
        seed=args.seed,
        test_size=args.test_size,
        c=args.c,
        max_iter=args.max_iter,
        label_noise=args.label_noise,
    )
    result = train(config)
    print(
        json.dumps(
            {
                "run_id": result.run_id,
                "model_name": result.model_name,
                "model_version": result.model_version,
                "alias": result.alias,
                "metrics": result.metrics,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
