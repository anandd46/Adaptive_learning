"""
Study Plan Repository — Phase 5.

Data access layer for StudyPlan and StudyPlanItem ORM objects.
"""
from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy.orm import Session, joinedload

from app.models.models import StudyPlan, StudyPlanItem


def _to_uuid(val: str | uuid.UUID) -> uuid.UUID:
    if isinstance(val, uuid.UUID):
        return val
    return uuid.UUID(str(val))


# ─── Study Plan ──────────────────────────────────────────────────────────────

def create_study_plan(
    db: Session,
    student_id: str | uuid.UUID,
    plan_date: date,
    *,
    plan_type: str = "daily",
    total_minutes: int = 30,
) -> StudyPlan:
    """
    Create a new StudyPlan record.

    NOTE: total_minutes is an estimated figure for display purposes only.
    It is derived from StudyPlanItem.duration_minutes sums and should not
    be treated as a validated learning-time prediction.
    """
    plan = StudyPlan(
        student_id=_to_uuid(student_id),
        plan_date=plan_date,
        plan_type=plan_type,
        total_minutes=total_minutes,
        status="active",
    )
    db.add(plan)
    db.flush()
    return plan


def add_plan_item(
    db: Session,
    plan_id: str | uuid.UUID,
    activity_type: str,
    order_index: int,
    *,
    topic_id: str | uuid.UUID | None = None,
    resource_id: str | uuid.UUID | None = None,
    duration_minutes: int = 20,
    reason: str | None = None,
) -> StudyPlanItem:
    """Add one activity to a study plan."""
    item = StudyPlanItem(
        plan_id=_to_uuid(plan_id),
        topic_id=_to_uuid(topic_id) if topic_id else None,
        resource_id=_to_uuid(resource_id) if resource_id else None,
        activity_type=activity_type,
        duration_minutes=duration_minutes,
        reason=reason,
        order_index=order_index,
        completed=False,
    )
    db.add(item)
    db.flush()
    return item


def get_active_study_plan(
    db: Session,
    student_id: str | uuid.UUID,
) -> StudyPlan | None:
    """Return the most recent active study plan for a student."""
    return (
        db.query(StudyPlan)
        .options(joinedload(StudyPlan.items))
        .filter(
            StudyPlan.student_id == _to_uuid(student_id),
            StudyPlan.status == "active",
        )
        .order_by(StudyPlan.plan_date.desc())
        .first()
    )


def get_study_plan_by_id(
    db: Session,
    plan_id: str | uuid.UUID,
) -> StudyPlan | None:
    return (
        db.query(StudyPlan)
        .options(joinedload(StudyPlan.items))
        .filter(StudyPlan.id == _to_uuid(plan_id))
        .first()
    )


def get_study_plans_for_student(
    db: Session,
    student_id: str | uuid.UUID,
    *,
    limit: int = 10,
) -> list[StudyPlan]:
    return (
        db.query(StudyPlan)
        .options(joinedload(StudyPlan.items))
        .filter(StudyPlan.student_id == _to_uuid(student_id))
        .order_by(StudyPlan.plan_date.desc())
        .limit(limit)
        .all()
    )


def expire_active_plans(
    db: Session,
    student_id: str | uuid.UUID,
) -> int:
    """Mark all active plans for a student as 'expired' before regeneration."""
    plans = (
        db.query(StudyPlan)
        .filter(
            StudyPlan.student_id == _to_uuid(student_id),
            StudyPlan.status == "active",
        )
        .all()
    )
    for p in plans:
        p.status = "expired"
    db.flush()
    return len(plans)


def update_plan_item_completed(
    db: Session,
    item: StudyPlanItem,
    completed: bool = True,
) -> StudyPlanItem:
    item.completed = completed
    if completed:
        item.completed_at = datetime.now(tz=timezone.utc)
    db.flush()
    return item


def get_plan_item_by_id(
    db: Session,
    item_id: str | uuid.UUID,
) -> StudyPlanItem | None:
    return (
        db.query(StudyPlanItem)
        .filter(StudyPlanItem.id == _to_uuid(item_id))
        .first()
    )
