"""Runs inference for a single request: validation, timing, confidence, input stats."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd

from modelwatch.registry import LoadedModel


class InvalidInputError(ValueError):
    """The request features do not match the model's input schema."""


@dataclass(frozen=True)
class PredictionResult:
    prediction: str
    confidence: float
    probabilities: dict[str, float]
    latency_ms: float
    input_features: dict[str, float]  # in model feature order
    input_stats: dict[str, float]


def compute_input_stats(values: Sequence[float]) -> dict[str, float]:
    """Per-request summary of the feature vector. Cheap, and enough to spot gross input shifts."""
    arr = np.asarray(values, dtype=float)
    return {
        "n_features": float(arr.size),
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


class Predictor:
    def __init__(self, loaded: LoadedModel) -> None:
        self._loaded = loaded

    @property
    def loaded_model(self) -> LoadedModel:
        return self._loaded

    @property
    def feature_names(self) -> list[str]:
        return self._loaded.feature_names

    @property
    def class_names(self) -> list[str]:
        return self._loaded.class_names

    @property
    def model_version(self) -> str:
        return self._loaded.version

    def validate(self, features: Mapping[str, float]) -> dict[str, float]:
        """Return the features ordered as the model expects, or raise InvalidInputError."""
        expected = self.feature_names
        missing = [name for name in expected if name not in features]
        extra = sorted(set(features) - set(expected))
        if missing or extra:
            parts = []
            if missing:
                parts.append(f"missing features: {missing}")
            if extra:
                parts.append(f"unexpected features: {extra}")
            raise InvalidInputError("; ".join(parts) + f"; expected exactly {expected}")

        ordered: dict[str, float] = {}
        for name in expected:
            value = float(features[name])
            if not math.isfinite(value):
                raise InvalidInputError(f"feature {name!r} must be finite, got {value!r}")
            ordered[name] = value
        return ordered

    def predict(self, features: Mapping[str, float]) -> PredictionResult:
        ordered = self.validate(features)
        frame = pd.DataFrame([ordered], columns=self.feature_names)

        start = perf_counter()
        proba_row = self._loaded.model.predict_proba(frame)[0]
        latency_ms = (perf_counter() - start) * 1000.0

        proba = np.asarray(proba_row, dtype=float)
        best = int(np.argmax(proba))
        probabilities = {
            name: float(p) for name, p in zip(self.class_names, proba.tolist(), strict=True)
        }
        return PredictionResult(
            prediction=self.class_names[best],
            confidence=float(proba[best]),
            probabilities=probabilities,
            latency_ms=latency_ms,
            input_features=ordered,
            input_stats=compute_input_stats(list(ordered.values())),
        )
