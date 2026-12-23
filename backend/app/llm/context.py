"""
Learner Context Builder — Phase 6.

Gathers learner state from Phases 2–5 and structures it into a
bounded, strongly-typed LearnerContext object.

Design rules:
  - Only include data that actually exists (no fabricated attributes).
  - Do NOT expose passwords, tokens, email, internal UUIDs unnecessarily.
  - Keep the context bounded — do not dump entire database records.
  - The context object is safe to include in LLM prompts.
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any

from sqlalchemy.orm import Session

from app.models.models import (
    KnowledgeGap,
    LearnerProfile,
    Recommendation,
    Student,
    StudentTopicMastery,
    StudyPlan,
    Topic,
)


# ─── Context Value Object ─────────────────────────────────────────────────────

@dataclass
class LearnerContext:
    """
    Bounded learner state passed to the LLM for personalisation.

    All fields are optional; the LLM prompt builder handles None gracefully.
    Internal IDs are excluded where possible to avoid leakage.
    """
    topic: str                           # topic title (string, not UUID)
    subtopic: str | None = None
    learning_objective: str | None = None

    # Mastery (from Phase 2)
    mastery_score: float | None = None        # [0, 1]
    mastery_level: str | None = None          # not_started|beginner|intermediate|advanced|mastered
    mastery_confidence: float | None = None   # [0, 1]
    recent_accuracy: float | None = None
    average_accuracy: float | None = None
    attempts: int | None = None

    # Engagement & Behaviour (from Phase 2 LearnerProfile)
    engagement_score: float | None = None
    current_streak_days: int | None = None
    overall_mastery: float | None = None

    # Knowledge Gap signals (from Phase 3)
    gap_score: float | None = None            # [0, 1]
    gap_severity: str | None = None           # low|medium|high|critical
    gap_evidence: dict[str, Any] = field(default_factory=dict)

    # Difficulty (from Phase 5)
    difficulty_level: str | None = None       # beginner|intermediate|advanced
    recommended_action: str | None = None

    # Mistakes and weak concepts (synthesised from gap evidence)
    previous_mistakes: list[str] = field(default_factory=list)
    weak_concepts: list[str] = field(default_factory=list)

    # Study plan context (from Phase 5)
    study_plan_context: str | None = None     # e.g. "Day 1 of 5"

    def to_prompt_dict(self) -> dict[str, Any]:
        """Return a clean dict safe for inclusion in LLM prompts."""
        return {
            "topic": self.topic,
            "subtopic": self.subtopic,
            "mastery_level": self.mastery_level or "unknown",
            "mastery_score": round(self.mastery_score, 2) if self.mastery_score is not None else None,
            "recent_accuracy": round(self.recent_accuracy, 2) if self.recent_accuracy is not None else None,
            "difficulty_level": self.difficulty_level or "intermediate",
            "gap_severity": self.gap_severity,
            "previous_mistakes": self.previous_mistakes[:5],  # bounded
            "weak_concepts": self.weak_concepts[:5],
            "learning_objective": self.learning_objective,
            "study_plan_context": self.study_plan_context,
        }


# ─── Builder ──────────────────────────────────────────────────────────────────

def _to_uuid(val: str | uuid.UUID | None) -> uuid.UUID | None:
    if val is None:
        return None
    if isinstance(val, uuid.UUID):
        return val
    try:
        return uuid.UUID(str(val))
    except (ValueError, AttributeError):
        return None


def build_learner_context(
    db: Session,
    student: Student,
    topic_name: str,
    topic_id: str | uuid.UUID | None = None,
    difficulty_level: str | None = None,
    recommended_action: str | None = None,
) -> LearnerContext:
    """
    Build a LearnerContext for a student/topic pair by pulling from
    existing Phase 2-5 data.

    Parameters
    ----------
    db                 : Database session.
    student            : Authenticated Student ORM object.
    topic_name         : Human-readable topic name (used if topic_id absent).
    topic_id           : Optional UUID to look up mastery and gap data.
    difficulty_level   : Override from Phase 5 recommendation, if available.
    recommended_action : e.g. "concept", "practice", "quiz".

    Returns
    -------
    LearnerContext with all available fields populated.
    """
    ctx = LearnerContext(
        topic=topic_name,
        difficulty_level=difficulty_level,
        recommended_action=recommended_action,
    )

    tid = _to_uuid(topic_id)

    # ─── Phase 2: Mastery ────────────────────────────────────────
    if tid:
        mastery: StudentTopicMastery | None = (
            db.query(StudentTopicMastery)
            .filter(
                StudentTopicMastery.student_id == student.id,
                StudentTopicMastery.topic_id == tid,
            )
            .first()
        )
        if mastery:
            ctx.mastery_score = mastery.mastery_score
            ctx.mastery_level = mastery.mastery_level
            ctx.mastery_confidence = mastery.confidence
            ctx.recent_accuracy = mastery.recent_accuracy
            ctx.average_accuracy = mastery.average_accuracy
            ctx.attempts = mastery.attempts

        # ─── Topic metadata ──────────────────────────────────────
        topic_obj: Topic | None = db.query(Topic).filter(Topic.id == tid).first()
        if topic_obj:
            ctx.topic = topic_obj.title
            if topic_obj.learning_objectives:
                objectives = topic_obj.learning_objectives
                if isinstance(objectives, list) and objectives:
                    ctx.learning_objective = objectives[0]

        # ─── Phase 3: Knowledge Gap ──────────────────────────────
        gap: KnowledgeGap | None = (
            db.query(KnowledgeGap)
            .filter(
                KnowledgeGap.student_id == student.id,
                KnowledgeGap.topic_id == tid,
                KnowledgeGap.is_active == True,
            )
            .first()
        )
        if gap:
            ctx.gap_score = gap.gap_score
            ctx.gap_severity = gap.severity
            ctx.gap_evidence = gap.evidence or {}
            ctx.weak_concepts = list(gap.affected_concepts or [])[:5]
            # Extract previous mistake labels from evidence
            mistakes = []
            if isinstance(gap.evidence, dict):
                if "incorrect_answers" in gap.evidence:
                    mistakes = [str(x) for x in gap.evidence["incorrect_answers"]][:5]
            ctx.previous_mistakes = mistakes

    # ─── Phase 2: Learner Profile ────────────────────────────────
    profile: LearnerProfile | None = (
        db.query(LearnerProfile)
        .filter(LearnerProfile.student_id == student.id)
        .first()
    )
    if profile:
        ctx.engagement_score = profile.engagement_score
        ctx.current_streak_days = profile.current_streak_days
        ctx.overall_mastery = profile.overall_mastery

    # ─── Phase 5: Active Study Plan ──────────────────────────────
    if not difficulty_level:
        # Infer difficulty from mastery if not explicitly provided
        if ctx.mastery_level in ("not_started", "beginner"):
            ctx.difficulty_level = "beginner"
        elif ctx.mastery_level == "intermediate":
            ctx.difficulty_level = "intermediate"
        elif ctx.mastery_level in ("advanced", "mastered"):
            ctx.difficulty_level = "advanced"

    return ctx
