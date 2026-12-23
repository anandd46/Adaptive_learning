"""
Recommendation Repository — Phase 5.

Data access layer for Recommendation and RecommendationEvidence ORM objects.
Follows the existing repository pattern (see analytics_repository.py and
knowledge_gap_repository.py).

All direct SQLAlchemy queries are confined to this module.
Business logic lives in adaptive/engine.py.
"""
from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.models.models import Recommendation, RecommendationEvidence


# ─── Helpers ─────────────────────────────────────────────────────────────────

def _to_uuid(val: str | uuid.UUID) -> uuid.UUID:
    if isinstance(val, uuid.UUID):
        return val
    return uuid.UUID(str(val))


# ─── Create / Upsert ─────────────────────────────────────────────────────────

def create_recommendation(
    db: Session,
    student_id: str | uuid.UUID,
    recommendation_type: str,
    score: float,
    confidence: float,
    *,
    topic_id: str | uuid.UUID | None = None,
    resource_id: str | uuid.UUID | None = None,
    priority: int = 5,
    context_snapshot: dict[str, Any] | None = None,
) -> Recommendation:
    """
    Persist a new Recommendation record.

    Args:
        db:                   SQLAlchemy session.
        student_id:           Student UUID.
        recommendation_type:  Action type string (e.g. "review_topic", "practice").
        score:                recommendation_score [0, 1] from the scoring engine.
        confidence:           Confidence estimate [0, 1].
                              NOTE: This is distinct from the ML model_probability.
        topic_id:             Optional topic UUID.
        resource_id:          Optional learning resource UUID.
        priority:             Integer 1 (highest) to 5 (lowest).
        context_snapshot:     JSON-serialisable snapshot of learner context.

    Returns:
        Persisted Recommendation ORM instance.
    """
    rec = Recommendation(
        student_id=_to_uuid(student_id),
        topic_id=_to_uuid(topic_id) if topic_id else None,
        resource_id=_to_uuid(resource_id) if resource_id else None,
        recommendation_type=recommendation_type,
        score=float(score),
        confidence=float(confidence),
        priority=int(priority),
        status="pending",
        context_snapshot=context_snapshot or {},
    )
    db.add(rec)
    db.flush()
    return rec


def add_recommendation_evidence(
    db: Session,
    recommendation_id: str | uuid.UUID,
    factor_name: str,
    factor_value: float | None,
    factor_weight: float | None,
    human_explanation: str | None = None,
    display_order: int = 0,
) -> RecommendationEvidence:
    """
    Persist a RecommendationEvidence row.

    Evidence rows explain WHY a recommendation was generated.
    shap_value is always None in Phase 5 (Phase 8 adds SHAP).
    """
    ev = RecommendationEvidence(
        recommendation_id=_to_uuid(recommendation_id),
        factor_name=factor_name,
        factor_value=factor_value,
        factor_weight=factor_weight,
        shap_value=None,            # Phase 8 — not yet available
        human_explanation=human_explanation,
        display_order=display_order,
    )
    db.add(ev)
    db.flush()
    return ev


# ─── Queries ─────────────────────────────────────────────────────────────────

def get_recommendations_for_student(
    db: Session,
    student_id: str | uuid.UUID,
    *,
    status: str | None = None,
    limit: int = 20,
    offset: int = 0,
) -> list[Recommendation]:
    """
    Return a student's recommendations, ordered by priority then score desc.

    Args:
        status:  Optional filter ("pending", "accepted", "rejected", etc.).
    """
    q = (
        db.query(Recommendation)
        .filter(Recommendation.student_id == _to_uuid(student_id))
    )
    if status:
        q = q.filter(Recommendation.status == status)
    return (
        q.order_by(Recommendation.priority.asc(), Recommendation.score.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )


def get_recommendation_by_id(
    db: Session,
    recommendation_id: str | uuid.UUID,
) -> Recommendation | None:
    return (
        db.query(Recommendation)
        .filter(Recommendation.id == _to_uuid(recommendation_id))
        .first()
    )


def update_recommendation_status(
    db: Session,
    recommendation: Recommendation,
    new_status: str,
) -> Recommendation:
    """
    Update recommendation status.

    Valid transitions (not enforced here — enforced at API layer):
      pending → accepted | rejected | expired
      accepted → completed | expired
    """
    recommendation.status = new_status
    if new_status in ("accepted", "completed"):
        recommendation.acted_on_at = datetime.now(tz=timezone.utc)
    db.flush()
    return recommendation


def expire_pending_recommendations(
    db: Session,
    student_id: str | uuid.UUID,
) -> int:
    """
    Mark all pending recommendations for a student as 'expired'.
    Called before generating a fresh set.

    Returns:
        Number of rows updated.
    """
    result = (
        db.query(Recommendation)
        .filter(
            Recommendation.student_id == _to_uuid(student_id),
            Recommendation.status == "pending",
        )
        .all()
    )
    count = 0
    for rec in result:
        rec.status = "expired"
        count += 1
    db.flush()
    return count


def count_pending_recommendations(
    db: Session,
    student_id: str | uuid.UUID,
) -> int:
    return (
        db.query(Recommendation)
        .filter(
            Recommendation.student_id == _to_uuid(student_id),
            Recommendation.status == "pending",
        )
        .count()
    )
