
from __future__ import annotations

from sqlalchemy.orm import Session

from api.models import Translation


def save_translation(
    db: Session,
    source_text: str,
    translated_text: str,
    direction: str,
    model_version_id: int | None = None,
    user_id: int | None = None,
) -> Translation:
    """Save one successful translation in PostgreSQL."""

    record = Translation(
        source_text=source_text,
        translated_text=translated_text,
        direction=direction,
        model_version_id=model_version_id,
        user_id=user_id,
    )

    try:
        db.add(record)
        db.commit()
        db.refresh(record)
        return record

    except Exception:
        db.rollback()
        raise


def get_translation_history(
    db: Session,
    limit: int = 50,
    offset: int = 0,
) -> list[Translation]:
    """Retrieve recent translation records."""

    return (
        db.query(Translation)
        .order_by(Translation.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )


def get_translation_by_id(
    db: Session,
    translation_id: int,
) -> Translation | None:
    """Retrieve one translation by its database ID."""

    return (
        db.query(Translation)
        .filter(Translation.id == translation_id)
        .first()
    )


def delete_translation(
    db: Session,
    translation_id: int,
) -> bool:
    """Delete one translation record."""

    record = get_translation_by_id(db, translation_id)

    if record is None:
        return False

    try:
        db.delete(record)
        db.commit()
        return True

    except Exception:
        db.rollback()
        raise
