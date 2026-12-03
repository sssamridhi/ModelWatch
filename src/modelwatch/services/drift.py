"""Data drift: recent inference inputs vs the baseline logged with the served model.

Evidently does the statistics (per-feature two-sample tests). This module owns the framing:
which rows form the current window, when there is too little data to say anything, how the
result is turned into a typed report, where HTML reports go, and how metrics are updated.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from modelwatch.config import Settings
from modelwatch.db.models import InferenceLog
from modelwatch.registry import LoadedModel
from modelwatch.schemas import DriftReportResponse, FeatureDrift
from modelwatch.services.inference_log import InferenceLogStore
from modelwatch.services.metrics import Metrics

logger = logging.getLogger(__name__)

# Kolmogorov-Smirnov on each numeric feature; drift when p-value < threshold.
STATTEST = "ks"
THRESHOLD = 0.05
# Dataset-level drift when at least this share of features drifted.
DATASET_DRIFT_SHARE = 0.5

LATEST_REPORT_NAME = "latest.html"


@dataclass(frozen=True)
class DriftComputation:
    report: DriftReportResponse
    snapshot: Any | None  # Evidently snapshot, kept only to save HTML


def current_frame(rows: Sequence[InferenceLog], feature_names: list[str]) -> pd.DataFrame:
    """Inputs of successful predictions in the window, as a frame in model feature order."""
    records = [
        {name: float(row.input_features[name]) for name in feature_names}
        for row in rows
        if row.status == "ok" and all(name in row.input_features for name in feature_names)
    ]
    return pd.DataFrame.from_records(records, columns=feature_names)


def evidently_feature_drift(
    reference: pd.DataFrame, current: pd.DataFrame, feature_names: list[str]
) -> tuple[list[FeatureDrift], Any]:
    """Run Evidently per-feature drift and return typed results plus the snapshot."""
    # Imported here: Evidently takes tens of seconds to import on some machines, and only
    # drift runs need it. API startup and non-drift code paths stay fast.
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift

    definition = DataDefinition(numerical_columns=feature_names)
    reference_ds = Dataset.from_pandas(reference[feature_names], data_definition=definition)
    current_ds = Dataset.from_pandas(current[feature_names], data_definition=definition)

    report = Report(
        [ValueDrift(column=name, method=STATTEST, threshold=THRESHOLD) for name in feature_names]
    )
    snapshot = report.run(current_ds, reference_ds)

    scores = _value_drift_scores(snapshot.dict(), feature_names)
    results = [
        FeatureDrift(
            feature=name,
            drift_score=scores[name],
            stattest=STATTEST,
            threshold=THRESHOLD,
            drifted=scores[name] < THRESHOLD,  # KS reports a p-value
            reference_mean=float(reference[name].mean()),
            current_mean=float(current[name].mean()),
        )
        for name in feature_names
    ]
    return results, snapshot


def _value_drift_scores(
    snapshot_dict: dict[str, Any], feature_names: list[str]
) -> dict[str, float]:
    """Map feature -> drift score from a snapshot's dict(); robust to metric id formatting."""
    scores: dict[str, float] = {}
    wanted = set(feature_names)
    for metric in snapshot_dict.get("metrics", []):
        config = metric.get("config") or {}
        column = config.get("column")
        if column is None:
            # Older/newer formats: fall back to the display name "ValueDrift(column=x,...)".
            label = str(metric.get("metric_name") or metric.get("metric_id") or "")
            column = next(
                (n for n in feature_names if f"column={n}," in label or f"column={n})" in label),
                None,
            )
        if column not in wanted:
            continue
        value = metric.get("value")
        scores[str(column)] = float(value["value"] if isinstance(value, dict) else value)
    missing = [name for name in feature_names if name not in scores]
    if missing:
        raise RuntimeError(f"Evidently returned no drift score for {missing}")
    return scores


class DriftService:
    def __init__(self, settings: Settings, log_store: InferenceLogStore, metrics: Metrics) -> None:
        self._settings = settings
        self._log_store = log_store
        self._metrics = metrics
        self._report_dir = Path(settings.drift_report_dir)

    @property
    def latest_report_path(self) -> Path:
        return self._report_dir / LATEST_REPORT_NAME

    def compute(
        self,
        loaded: LoadedModel,
        *,
        window_minutes: int | None = None,
        until: datetime | None = None,
    ) -> DriftComputation:
        window = window_minutes or self._settings.drift_window_minutes
        until = until or datetime.now(timezone.utc)
        since = until - timedelta(minutes=window)
        min_rows = self._settings.drift_min_rows

        base: dict[str, Any] = {
            "computed_at": until,
            "model_name": loaded.name,
            "model_version": loaded.version,
            "window_minutes": window,
            "since": since,
            "until": until,
            "min_rows_required": min_rows,
            "dataset_drift": False,
            "drift_share": 0.0,
            "drifted_features": [],
            "features": [],
        }

        if loaded.baseline is None:
            return DriftComputation(
                DriftReportResponse(
                    status="no_baseline",
                    reference_rows=0,
                    current_rows=0,
                    detail="the served model's run has no baseline/reference.csv artifact",
                    **base,
                ),
                None,
            )

        reference = loaded.baseline
        missing = [name for name in loaded.feature_names if name not in reference.columns]
        if missing:
            return DriftComputation(
                DriftReportResponse(
                    status="no_baseline",
                    reference_rows=len(reference),
                    current_rows=0,
                    detail=f"baseline lacks feature columns {missing}",
                    **base,
                ),
                None,
            )

        rows = self._log_store.fetch_window(since, until)
        current = current_frame(rows, loaded.feature_names)
        if len(current) < min_rows:
            return DriftComputation(
                DriftReportResponse(
                    status="insufficient_data",
                    reference_rows=len(reference),
                    current_rows=len(current),
                    detail=f"need at least {min_rows} successful predictions in the window",
                    **base,
                ),
                None,
            )

        features, snapshot = evidently_feature_drift(reference, current, loaded.feature_names)
        drifted = [f.feature for f in features if f.drifted]
        share = len(drifted) / len(features) if features else 0.0
        dataset_drift = share >= DATASET_DRIFT_SHARE
        base.update(
            dataset_drift=dataset_drift,
            drift_share=share,
            drifted_features=drifted,
            features=features,
        )
        return DriftComputation(
            DriftReportResponse(
                status="drift_detected" if dataset_drift else "ok",
                reference_rows=len(reference),
                current_rows=len(current),
                detail=None,
                **base,
            ),
            snapshot,
        )

    def run(
        self,
        loaded: LoadedModel,
        *,
        window_minutes: int | None = None,
        save_html: bool = False,
    ) -> DriftReportResponse:
        """Compute drift, record metrics, optionally write the Evidently HTML report."""
        computation = self.compute(loaded, window_minutes=window_minutes)
        report = computation.report
        self._metrics.observe_drift(report)
        if save_html and computation.snapshot is not None:
            self._save_html(computation.snapshot, report)
        logger.info(
            "drift run: status=%s version=%s current_rows=%d share=%.2f drifted=%s",
            report.status,
            report.model_version,
            report.current_rows,
            report.drift_share,
            report.drifted_features,
        )
        return report

    def _save_html(self, snapshot: Any, report: DriftReportResponse) -> Path:
        self._report_dir.mkdir(parents=True, exist_ok=True)
        stamp = report.computed_at.strftime("%Y%m%dT%H%M%SZ")
        path = self._report_dir / f"drift_v{report.model_version}_{stamp}.html"
        snapshot.save_html(str(path))
        latest = self.latest_report_path
        latest.write_bytes(path.read_bytes())
        return path
