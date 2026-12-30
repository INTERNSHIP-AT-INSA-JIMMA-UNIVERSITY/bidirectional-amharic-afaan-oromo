
from __future__ import annotations

from datetime import datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from api.database import Base


# ============================================================
# 1. USERS
# ============================================================

class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, index=True
    )
    username: Mapped[str] = mapped_column(
        String(100), unique=True, nullable=False
    )
    email: Mapped[str | None] = mapped_column(
        String(255), unique=True, nullable=True
    )
    password_hash: Mapped[str | None] = mapped_column(
        String(255), nullable=True
    )
    role: Mapped[str] = mapped_column(
        String(30), default="user", server_default="user"
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, default=True, server_default="true"
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
    )

    __table_args__ = (
        CheckConstraint(
            "role IN ('user', 'admin')",
            name="ck_users_role",
        ),
    )


# ============================================================
# 2. MODEL VERSIONS
# ============================================================

class ModelVersion(Base):
    __tablename__ = "model_versions"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, index=True
    )
    version_name: Mapped[str] = mapped_column(
        String(100), unique=True, nullable=False
    )
    architecture: Mapped[str] = mapped_column(
        String(100), nullable=False
    )
    checkpoint_path: Mapped[str] = mapped_column(
        Text, nullable=False
    )
    tokenizer_path: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )
    description: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )
    is_active: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default="false"
    )
    model_metadata: Mapped[dict[str, Any] | None] = mapped_column(
        JSON, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )


# ============================================================
# 3. TRANSLATIONS
# ============================================================

class Translation(Base):
    __tablename__ = "translations"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, index=True
    )
    user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    model_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_versions.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    source_text: Mapped[str] = mapped_column(
        Text, nullable=False
    )
    translated_text: Mapped[str] = mapped_column(
        Text, nullable=False
    )
    direction: Mapped[str] = mapped_column(
        String(20), nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        CheckConstraint(
            "direction IN ('am_to_om', 'om_to_am')",
            name="ck_translations_direction",
        ),
        Index(
            "ix_translations_created_at",
            "created_at",
        ),
    )


# ============================================================
# 4. TRANSLATION FEEDBACK
# ============================================================

class Feedback(Base):
    __tablename__ = "feedback"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, index=True
    )
    translation_id: Mapped[int] = mapped_column(
        ForeignKey("translations.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    rating: Mapped[int] = mapped_column(
        Integer, nullable=False
    )
    comment: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        CheckConstraint(
            "rating >= 1 AND rating <= 5",
            name="ck_feedback_rating",
        ),
    )


# ============================================================
# 5. BILINGUAL GLOSSARY
# ============================================================

class Glossary(Base):
    __tablename__ = "glossary"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, index=True
    )
    source_term: Mapped[str] = mapped_column(
        Text, nullable=False
    )
    target_term: Mapped[str] = mapped_column(
        Text, nullable=False
    )
    source_language: Mapped[str] = mapped_column(
        String(30), nullable=False
    )
    target_language: Mapped[str] = mapped_column(
        String(30), nullable=False
    )
    domain: Mapped[str | None] = mapped_column(
        String(150), nullable=True
    )
    notes: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )
    created_by: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        CheckConstraint(
            "source_language IN ('amharic', 'afaan_oromo')",
            name="ck_glossary_source_language",
        ),
        CheckConstraint(
            "target_language IN ('amharic', 'afaan_oromo')",
            name="ck_glossary_target_language",
        ),
        CheckConstraint(
            "source_language <> target_language",
            name="ck_glossary_different_languages",
        ),
        UniqueConstraint(
            "source_term",
            "target_term",
            "source_language",
            "target_language",
            name="uq_glossary_translation",
        ),
    )


# ============================================================
# 6. DATASET VERSIONS
# ============================================================

class DatasetVersion(Base):
    __tablename__ = "dataset_versions"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, index=True
    )
    dataset_name: Mapped[str] = mapped_column(
        String(150), nullable=False
    )
    version: Mapped[str] = mapped_column(
        String(100), nullable=False
    )
    dataset_path: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )
    total_rows: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    train_rows: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    validation_rows: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    test_rows: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    description: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )
    dataset_metadata: Mapped[dict[str, Any] | None] = mapped_column(
        JSON, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        UniqueConstraint(
            "dataset_name",
            "version",
            name="uq_dataset_name_version",
        ),
        CheckConstraint(
            "total_rows IS NULL OR total_rows >= 0",
            name="ck_dataset_total_rows",
        ),
        CheckConstraint(
            "train_rows IS NULL OR train_rows >= 0",
            name="ck_dataset_train_rows",
        ),
        CheckConstraint(
            "validation_rows IS NULL OR validation_rows >= 0",
            name="ck_dataset_validation_rows",
        ),
        CheckConstraint(
            "test_rows IS NULL OR test_rows >= 0",
            name="ck_dataset_test_rows",
        ),
    )


# ============================================================
# 7. TRAINING RUNS
# ============================================================

class TrainingRun(Base):
    __tablename__ = "training_runs"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, index=True
    )
    experiment_name: Mapped[str] = mapped_column(
        String(200), nullable=False
    )
    model_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("model_versions.id", ondelete="SET NULL"),
        nullable=True,
    )
    dataset_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("dataset_versions.id", ondelete="SET NULL"),
        nullable=True,
    )
    status: Mapped[str] = mapped_column(
        String(30), default="planned", server_default="planned"
    )
    epochs_completed: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0"
    )
    global_step: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0"
    )
    checkpoint_path: Mapped[str | None] = mapped_column(
        Text, nullable=True
    )
    hyperparameters: Mapped[dict[str, Any] | None] = mapped_column(
        JSON, nullable=True
    )
    final_metrics: Mapped[dict[str, Any] | None] = mapped_column(
        JSON, nullable=True
    )
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    completed_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        CheckConstraint(
            "status IN ('planned', 'running', 'completed', 'failed', 'cancelled')",
            name="ck_training_runs_status",
        ),
        CheckConstraint(
            "epochs_completed >= 0 AND global_step >= 0",
            name="ck_training_runs_progress",
        ),
    )


# ============================================================
# 8. EVALUATION RESULTS
# ============================================================

class EvaluationResult(Base):
    __tablename__ = "evaluation_results"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, index=True
    )
    model_version_id: Mapped[int] = mapped_column(
        ForeignKey("model_versions.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    dataset_version_id: Mapped[int | None] = mapped_column(
        ForeignKey("dataset_versions.id", ondelete="SET NULL"),
        nullable=True,
    )
    metric_name: Mapped[str] = mapped_column(
        String(100), nullable=False
    )
    metric_value: Mapped[float] = mapped_column(
        Float, nullable=False
    )
    split: Mapped[str] = mapped_column(
        String(30), default="test", server_default="test"
    )
    direction: Mapped[str | None] = mapped_column(
        String(20), nullable=True
    )
    details: Mapped[dict[str, Any] | None] = mapped_column(
        JSON, nullable=True
    )
    evaluated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        CheckConstraint(
            "split IN ('train', 'validation', 'test')",
            name="ck_evaluation_split",
        ),
        CheckConstraint(
            "direction IS NULL OR direction IN ('am_to_om', 'om_to_am')",
            name="ck_evaluation_direction",
        ),
        Index(
            "ix_evaluation_metric_name",
            "metric_name",
        ),
    )


# ============================================================
# 9. API EVENTS / MONITORING
# ============================================================

class APIEvent(Base):
    __tablename__ = "api_events"

    id: Mapped[int] = mapped_column(
        Integer, primary_key=True, index=True
    )
    user_id: Mapped[int | None] = mapped_column(
        ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    event_type: Mapped[str] = mapped_column(
        String(100), nullable=False
    )
    endpoint: Mapped[str | None] = mapped_column(
        String(255), nullable=True
    )
    method: Mapped[str | None] = mapped_column(
        String(10), nullable=True
    )
    status_code: Mapped[int | None] = mapped_column(
        Integer, nullable=True
    )
    duration_ms: Mapped[float | None] = mapped_column(
        Float, nullable=True
    )
    details: Mapped[dict[str, Any] | None] = mapped_column(
        JSON, nullable=True
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )

    __table_args__ = (
        Index(
            "ix_api_events_created_at",
            "created_at",
        ),
    )
