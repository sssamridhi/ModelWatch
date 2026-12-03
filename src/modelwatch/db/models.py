"""ORM models. One table: one row per prediction request that reached the model."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import JSON, Boolean, DateTime, Float, Index, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

# Plain JSON everywhere, JSONB on PostgreSQL so the columns are indexable/queryable.
JSONType = JSON().with_variant(JSONB(), "postgresql")


class Base(DeclarativeBase):
    pass


class InferenceLog(Base):
    __tablename__ = "inference_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    model_name: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(32), nullable=False)

    latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)

    # Raw input (needed later for drift) and per-request summary statistics.
    input_features: Mapped[dict[str, Any]] = mapped_column(JSONType, nullable=False)
    input_stats: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)

    prediction: Mapped[str | None] = mapped_column(String(64), nullable=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    probabilities: Mapped[dict[str, Any] | None] = mapped_column(JSONType, nullable=True)

    status: Mapped[str] = mapped_column(String(16), nullable=False)  # "ok" | "error"
    error_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    # Shadow scoring by the challenger version (null when no challenger was loaded).
    challenger_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    challenger_prediction: Mapped[str | None] = mapped_column(String(64), nullable=True)
    challenger_confidence: Mapped[float | None] = mapped_column(Float, nullable=True)
    challenger_latency_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    agreement: Mapped[bool | None] = mapped_column(Boolean, nullable=True)

    # Delayed ground truth attached via POST /feedback.
    actual_label: Mapped[str | None] = mapped_column(String(64), nullable=True)
    is_correct: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    challenger_correct: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    feedback_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        Index("ix_inference_logs_timestamp", "timestamp"),
        Index("ix_inference_logs_model_version", "model_version"),
        Index("ix_inference_logs_status", "status"),
        Index("ix_inference_logs_prediction", "prediction"),
    )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"InferenceLog(request_id={self.request_id!r}, model_version={self.model_version!r}, "
            f"prediction={self.prediction!r}, status={self.status!r})"
        )
