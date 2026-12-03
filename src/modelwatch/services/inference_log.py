"""Write and read inference records. Writes are guarded so a DB failure never fails a prediction."""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from modelwatch.db.models import InferenceLog

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class InferenceRecord:
    """Everything we know about one prediction request."""

    request_id: str
    timestamp: datetime
    model_name: str
    model_version: str
    input_features: dict[str, Any]
    status: str  # "ok" | "error"
    latency_ms: float | None = None
    input_stats: dict[str, Any] | None = None
    prediction: str | None = None
    confidence: float | None = None
    probabilities: dict[str, Any] | None = None
    error_type: str | None = None
    error_message: str | None = None
    # Shadow scoring by the challenger, when one is loaded.
    challenger_version: str | None = None
    challenger_prediction: str | None = None
    challenger_confidence: float | None = None
    challenger_latency_ms: float | None = None
    agreement: bool | None = None


class InferenceLogStore:
    def __init__(self, session_factory: sessionmaker[Session]) -> None:
        self._session_factory = session_factory

    def write(self, record: InferenceRecord) -> bool:
        """Persist one record. Returns False (and logs) instead of raising on DB errors."""
        try:
            with self._session_factory() as session, session.begin():
                session.add(InferenceLog(**asdict(record)))
            return True
        except SQLAlchemyError:
            logger.exception("failed to write inference log for request %s", record.request_id)
            return False

    def fetch_window(
        self, since: datetime, until: datetime, *, model_version: str | None = None
    ) -> list[InferenceLog]:
        stmt = (
            select(InferenceLog)
            .where(InferenceLog.timestamp >= since, InferenceLog.timestamp <= until)
            .order_by(InferenceLog.timestamp)
        )
        if model_version is not None:
            stmt = stmt.where(InferenceLog.model_version == model_version)
        with self._session_factory() as session:
            rows = list(session.scalars(stmt))
        for row in rows:
            # SQLite drops tzinfo; everything we write is UTC.
            if row.timestamp.tzinfo is None:
                row.timestamp = row.timestamp.replace(tzinfo=timezone.utc)
        return rows

    def get(self, request_id: str) -> InferenceLog | None:
        with self._session_factory() as session:
            return session.scalars(
                select(InferenceLog).where(InferenceLog.request_id == request_id)
            ).first()

    def record_feedback(self, request_id: str, actual_label: str) -> InferenceLog | None:
        """Attach ground truth to a logged prediction. Returns None for an unknown request id.

        Grades both the champion's prediction and, when present, the challenger's shadow
        prediction. Re-submitting feedback overwrites the previous label.
        """
        with self._session_factory() as session, session.begin():
            row = session.scalars(
                select(InferenceLog).where(InferenceLog.request_id == request_id)
            ).first()
            if row is None:
                return None
            row.actual_label = actual_label
            row.is_correct = row.prediction == actual_label if row.prediction else None
            row.challenger_correct = (
                row.challenger_prediction == actual_label if row.challenger_prediction else None
            )
            row.feedback_at = datetime.now(timezone.utc)
            session.flush()
            session.refresh(row)
            session.expunge(row)
            return row

    def count(self) -> int:
        with self._session_factory() as session:
            return int(session.scalar(select(func.count(InferenceLog.id))) or 0)

    def ping(self) -> bool:
        try:
            with self._session_factory() as session:
                session.execute(text("SELECT 1"))
            return True
        except SQLAlchemyError:
            logger.exception("inference log store unreachable")
            return False
