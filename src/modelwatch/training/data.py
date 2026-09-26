"""Deterministic dataset loading. Iris: 4 numeric features, 3 classes, no download needed."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split

DATASET_NAME = "sklearn-iris"
TARGET_COLUMN = "species"
FEATURE_NAMES: list[str] = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


@dataclass(frozen=True)
class DatasetSplit:
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    feature_names: list[str]
    class_names: list[str]

    @property
    def train_frame(self) -> pd.DataFrame:
        """Features + target for the training rows. Logged as the drift baseline."""
        frame = self.x_train.copy()
        frame[TARGET_COLUMN] = self.y_train.values
        return frame


def load_iris_frame() -> pd.DataFrame:
    """Iris as a DataFrame with snake_case features and string class labels."""
    raw = load_iris()
    frame = pd.DataFrame(raw.data, columns=FEATURE_NAMES)
    frame[TARGET_COLUMN] = pd.Series(raw.target).map(lambda i: str(raw.target_names[i]))
    return frame


def load_dataset(*, test_size: float = 0.25, seed: int = 42) -> DatasetSplit:
    frame = load_iris_frame()
    x = frame[FEATURE_NAMES]
    y = frame[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=test_size, random_state=seed, stratify=y
    )
    return DatasetSplit(
        x_train=x_train.reset_index(drop=True),
        x_test=x_test.reset_index(drop=True),
        y_train=y_train.reset_index(drop=True),
        y_test=y_test.reset_index(drop=True),
        feature_names=list(FEATURE_NAMES),
        class_names=sorted(y.unique().tolist()),
    )
