"""
Study Plan Generator — Phase 5.

Transforms a prioritised list of recommendation candidates into a structured
daily study plan persisted to the StudyPlan / StudyPlanItem tables.

Design constraints:
  - Maximum activities per plan:  configurable (default 8).
  - Maximum repeated topic:       1 activity per topic per plan.
  - If no candidates exist:       an empty (but valid) plan is returned.
  - Duration estimates:           taken from Topic.estimated_minutes if available;
                                  otherwise a safe configurable default is used.
  - No LLM content is generated here (Phase 6).
  - No time-slot scheduling is attempted; plans are activity-ordered, not timed.
"""
from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.models.models import StudyPlan, StudyPlanItem, Topic
from app.repositories.study_plan_repository import (
    add_plan_item,
    create_study_plan,
    expire_active_plans,
    get_active_study_plan,
)

logger = logging.getLogger(__name__)


# ─── Config ──────────────────────────────────────────────────────────────────

# Configurable defaults — not research-validated
_DEFAULT_MAX_ITEMS: int = 8
_DEFAULT_FALLBACK_DURATION: int = 20     # minutes (used when topic has no estimate)
_DEFAULT_PLAN_TYPE: str = "daily"


# ─── Result Objects ──────────────────────────────────────────────────────────

@dataclass
class StudyPlanSummary:
    """
    Lightweight view of a generated study plan.

    Returned to the API without requiring ORM serialisation.
    """
    plan_id: uuid.UUID
    student_id: uuid.UUID
    plan_date: date
    plan_type: str
    total_minutes: int
    status: str
    items: list[dict[str, Any]] = field(default_factory=list)
    generated_at: str = ""


# ─── Topic Duration Helper ────────────────────────────────────────────────────

def _get_topic_duration(
    db: Session,
    topic_id: uuid.UUID,
    action_type: str,
) -> int:
    """
    Return estimated duration in minutes for an activity on a topic.

    Falls back to _DEFAULT_FALLBACK_DURATION if the topic has no estimate.
    Applies a heuristic multiplier per action type:
      quiz / practice   → 50% of topic estimate (shorter assessment)
      review            → 75%
      remedial / other  → 100%
    """
    topic = db.query(Topic).filter(Topic.id == topic_id).first()
    base = (topic.estimated_minutes or _DEFAULT_FALLBACK_DURATION) if topic else _DEFAULT_FALLBACK_DURATION

    multipliers = {
        "quiz": 0.50,
        "practice": 0.50,
        "review_topic": 0.75,
        "remedial_learning": 1.00,
        "advanced_learning": 1.00,
    }
    multiplier = multipliers.get(action_type, 1.00)
    return max(5, int(base * multiplier))


# ─── Study Plan Builder ──────────────────────────────────────────────────────

def generate_study_plan(
    db: Session,
    student_id: str | uuid.UUID,
    candidates: list[dict[str, Any]],
    *,
    max_items: int = _DEFAULT_MAX_ITEMS,
    plan_date: date | None = None,
    plan_type: str = _DEFAULT_PLAN_TYPE,
    expire_previous: bool = True,
) -> StudyPlanSummary:
    """
    Generate and persist a personalised study plan.

    Steps:
      1. Optionally expire the current active plan.
      2. Select up to max_items unique-topic candidates.
      3. Create a StudyPlan record.
      4. Create StudyPlanItem rows in priority order.
      5. Return a StudyPlanSummary.

    Args:
        db:              SQLAlchemy session.
        student_id:      Student UUID.
        candidates:      Sorted list of recommendation dicts (same format as
                         generate_learning_path input).  Should already be
                         sorted by priority/score.
        max_items:       Maximum activities in the plan.
        plan_date:       Plan date; defaults to today (UTC).
        plan_type:       "daily" or "weekly".
        expire_previous: If True, expire all active plans before creating new one.

    Returns:
        StudyPlanSummary (not ORM-dependent).
    """
    sid = uuid.UUID(str(student_id)) if not isinstance(student_id, uuid.UUID) else student_id
    today = plan_date or datetime.now(timezone.utc).date()

    # ── Expire previous active plans ──────────────────────────────────────
    if expire_previous:
        expired = expire_active_plans(db, sid)
        if expired:
            logger.info("Expired %d active study plan(s) for student %s", expired, sid)

    # ── Deduplicate topics, respect max_items ─────────────────────────────
    seen: set[str] = set()
    selected: list[dict[str, Any]] = []
    for c in candidates:
        tid = str(c.get("topic_id", ""))
        if not tid:
            continue
        if tid in seen:
            continue
        seen.add(tid)
        selected.append(c)
        if len(selected) >= max_items:
            break

    # ── Compute total estimated minutes ───────────────────────────────────
    total_minutes = 0
    for c in selected:
        try:
            tid = uuid.UUID(str(c["topic_id"]))
            dur = _get_topic_duration(db, tid, str(c.get("action_type", "practice")))
        except Exception:
            dur = _DEFAULT_FALLBACK_DURATION
        c["_duration"] = dur
        total_minutes += dur

    # ── Create StudyPlan ──────────────────────────────────────────────────
    plan = create_study_plan(
        db,
        sid,
        today,
        plan_type=plan_type,
        total_minutes=total_minutes,
    )

    # ── Create StudyPlanItems ─────────────────────────────────────────────
    plan_items: list[dict[str, Any]] = []
    for idx, c in enumerate(selected):
        try:
            topic_uuid = uuid.UUID(str(c["topic_id"]))
        except ValueError:
            continue

        action = str(c.get("action_type", "practice"))
        duration = int(c.get("_duration", _DEFAULT_FALLBACK_DURATION))

        reason_parts: list[str] = []
        gap_sev = c.get("gap_severity", "none")
        if gap_sev and gap_sev != "none":
            reason_parts.append(f"Knowledge gap: {gap_sev}")
        mastery = c.get("mastery_score", 0.0)
        reason_parts.append(f"Mastery: {mastery:.0%}")
        reason = "; ".join(reason_parts)

        item = add_plan_item(
            db,
            plan.id,
            activity_type=action,
            order_index=idx,
            topic_id=topic_uuid,
            duration_minutes=duration,
            reason=reason,
        )

        plan_items.append({
            "id": str(item.id),
            "order_index": idx,
            "topic_id": str(topic_uuid),
            "topic_title": str(c.get("topic_title", "Unknown")),
            "activity_type": action,
            "duration_minutes": duration,
            "reason": reason,
            "difficulty": str(c.get("difficulty", "beginner")),
            "completed": False,
        })

    db.commit()

    logger.info(
        "Generated study plan: student=%s date=%s items=%d total_min=%d",
        sid,
        today,
        len(plan_items),
        total_minutes,
    )

    return StudyPlanSummary(
        plan_id=plan.id,
        student_id=sid,
        plan_date=today,
        plan_type=plan.plan_type,
        total_minutes=total_minutes,
        status="active",
        items=plan_items,
        generated_at=datetime.now(timezone.utc).isoformat(),
    )
