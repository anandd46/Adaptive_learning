"""
Adaptive Engine — Phase 5 Central Orchestration Service.

Coordinates the complete Phase 5 pipeline:

  LearnerProfile
        +
  StudentTopicMastery
        +
  KnowledgeGaps (Phase 3)
        +
  ML Predictions (Phase 4, optional)
        ↓
  Candidate Generation
        ↓
  Recommendation Scoring  (scoring.py)
        ↓
  Difficulty Adaptation   (difficulty.py)
        ↓
  Recommendation Persistence (recommendation_repository.py)
        ↓
  Learning Path Generation   (learning_path.py)
        ↓
  Study Plan Generation      (study_plan.py)

ALL business logic is in this module or its dependencies.
No business logic is placed directly in API route handlers.

DESIGN INVARIANTS:
  - Deterministic: same inputs → same outputs.
  - Graceful degradation: system works when ML is unavailable.
  - ML probability is one signal; it does NOT override rule-based signals.
  - recommendation_score ≠ model_probability ≠ confidence.
  - No random selection, no hard-coded single-threshold logic.
  - Phase 9 knowledge graph can transparently replace prerequisite resolution.
"""
from __future__ import annotations

import logging
import uuid
from datetime import date, datetime, timezone
from typing import Any

from sqlalchemy.orm import Session

from app.adaptive.difficulty import AdaptationContext, DifficultyLevel, adapt_difficulty, mastery_to_default_difficulty
from app.adaptive.learning_path import LearningPath, generate_learning_path
from app.adaptive.scoring import ScoringSignals, ScoringWeights, compute_recommendation_score, score_to_priority
from app.adaptive.study_plan import StudyPlanSummary, generate_study_plan
from app.config import get_settings
from app.models.models import KnowledgeGap, LearnerProfile, StudentTopicMastery, Topic
from app.repositories.knowledge_gap_repository import get_active_gaps_for_student
from app.repositories.recommendation_repository import (
    add_recommendation_evidence,
    create_recommendation,
    expire_pending_recommendations,
    get_recommendations_for_student,
)
from app.repositories.student_repository import get_student_by_user_id

logger = logging.getLogger(__name__)

# ─── Config ──────────────────────────────────────────────────────────────────
_DEFAULT_MAX_RECS = 10
_DEFAULT_MAX_PLAN_ITEMS = 8


# ─── ML Integration (Phase 4) ─────────────────────────────────────────────────

def _try_get_ml_signal(
    db: Session,
    student_id: uuid.UUID,
    topic_id: uuid.UUID,
) -> float | None:
    """
    Attempt to get the Phase 4 ML risk signal for a (student, topic) pair.

    Returns:
        model_probability of the 'at-risk' (class=1) outcome for the
        learning_risk task, or None if the model is unavailable or errors.

    IMPORTANT:
        The returned value is a RAW model probability — NOT a confidence score.
        It is used as one of several signals in the scoring formula.
    """
    try:
        from app.ml.persistence import model_exists
        from app.ml.prediction import predict_for_student_topic
        from app.ml.dataset import TASK_LEARNING_RISK

        if not model_exists(TASK_LEARNING_RISK, "random_forest"):
            return None

        result = predict_for_student_topic(
            db=db,
            student_id=student_id,
            topic_id=topic_id,
            task=TASK_LEARNING_RISK,
            model_name="random_forest",
        )
        # class_probabilities is {"0": p0, "1": p1}
        # at-risk probability is class "1"
        ml_prob = result.class_probabilities.get("1", 0.0)
        return float(ml_prob)

    except Exception as exc:
        logger.debug("ML signal unavailable for topic %s: %s", topic_id, exc)
        return None


# ─── Learner Context Assembly ─────────────────────────────────────────────────

def _get_learner_context(
    db: Session,
    student_id: uuid.UUID,
) -> dict[str, Any]:
    """
    Assemble learner context from Phase 2 (LearnerProfile + StudentTopicMastery).

    Returns a flat dict used as context_snapshot in Recommendation records.
    """
    profile: LearnerProfile | None = (
        db.query(LearnerProfile)
        .filter(LearnerProfile.student_id == student_id)
        .first()
    )

    mastery_records: list[StudentTopicMastery] = (
        db.query(StudentTopicMastery)
        .filter(StudentTopicMastery.student_id == student_id)
        .all()
    )

    context: dict[str, Any] = {
        "overall_mastery": profile.overall_mastery if profile else 0.0,
        "engagement_score": profile.engagement_score if profile else 0.5,
        "current_streak_days": profile.current_streak_days if profile else 0,
        "weak_topics": profile.weak_topics if profile else [],
        "strong_topics": profile.strong_topics if profile else [],
        "total_topics_with_mastery": len(mastery_records),
        "snapshot_at": datetime.now(timezone.utc).isoformat(),
    }
    return context


# ─── Candidate Generation ────────────────────────────────────────────────────

def _generate_candidates(
    db: Session,
    student_id: uuid.UUID,
    *,
    max_candidates: int = 20,
) -> list[dict[str, Any]]:
    """
    Generate candidate topics for recommendation.

    Strategy (Phase 5):
      1. Topics with active knowledge gaps (Phase 3) — highest priority pool.
      2. Topics with mastery records but below intermediate threshold.
      3. Topics not yet started by the student.

    Returns a list of candidate dicts (unsorted), each with:
      topic_id, topic_title, mastery_score, gap_score, gap_severity,
      recent_accuracy, engagement_score.
    """
    settings = get_settings()

    # ── Pool A: topics with active knowledge gaps ──────────────────────────
    gap_data = get_active_gaps_for_student(db, student_id)
    gap_by_topic: dict[str, dict[str, Any]] = {
        str(g["topic_id"]): g for g in gap_data
    }

    # ── Pool B: mastery records below threshold ────────────────────────────
    mastery_records: list[StudentTopicMastery] = (
        db.query(StudentTopicMastery)
        .filter(
            StudentTopicMastery.student_id == student_id,
            StudentTopicMastery.mastery_score < settings.mastery_intermediate_threshold,
        )
        .all()
    )
    mastery_by_topic: dict[str, StudentTopicMastery] = {
        str(m.topic_id): m for m in mastery_records
    }

    # ── Pool C: all active topics (for new students) ───────────────────────
    all_topics: list[Topic] = (
        db.query(Topic)
        .filter(Topic.is_active == True)
        .order_by(Topic.order_index)
        .limit(50)
        .all()
    )

    # ── Merge pools ────────────────────────────────────────────────────────
    seen: set[str] = set()
    candidates: list[dict[str, Any]] = []

    # Learner engagement score
    profile: LearnerProfile | None = (
        db.query(LearnerProfile)
        .filter(LearnerProfile.student_id == student_id)
        .first()
    )
    engagement_score = profile.engagement_score if profile else 0.5

    def _add_candidate(
        topic: Topic,
        mastery: StudentTopicMastery | None,
        gap: dict[str, Any] | None,
    ) -> None:
        tid = str(topic.id)
        if tid in seen:
            return
        seen.add(tid)

        ms = mastery.mastery_score if mastery else 0.0
        ra = mastery.recent_accuracy if mastery else 0.0

        candidates.append({
            "topic_id": topic.id,
            "topic_title": topic.title,
            "mastery_score": ms,
            "recent_accuracy": ra,
            "gap_score": gap["gap_score"] if gap else 0.0,
            "gap_severity": gap["severity"] if gap else "none",
            "gap_priority": gap["priority"] if gap else 5,
            "gap_confidence": gap["confidence"] if gap else 0.0,
            "engagement_score": engagement_score,
        })

    # Priority: gap topics first
    for gap in gap_data:
        topic = db.query(Topic).filter(Topic.id == gap["topic_id"]).first()
        if topic and topic.is_active:
            mastery = mastery_by_topic.get(str(gap["topic_id"]))
            _add_candidate(topic, mastery, gap)

    # Mastery records below threshold (no gap yet)
    for m in mastery_records:
        topic = db.query(Topic).filter(Topic.id == m.topic_id).first()
        if topic and topic.is_active:
            _add_candidate(topic, m, gap_by_topic.get(str(m.topic_id)))

    # Fill remaining from all active topics (new student or advanced)
    remaining = max_candidates - len(candidates)
    if remaining > 0:
        for topic in all_topics:
            if len(candidates) >= max_candidates:
                break
            m = mastery_by_topic.get(str(topic.id))
            _add_candidate(topic, m, gap_by_topic.get(str(topic.id)))

    return candidates[:max_candidates]


# ─── Core Engine: Generate Recommendations ────────────────────────────────────

def generate_recommendations(
    db: Session,
    student_id: str | uuid.UUID,
    *,
    max_recommendations: int = _DEFAULT_MAX_RECS,
    weights: ScoringWeights | None = None,
    expire_existing: bool = True,
) -> list[dict[str, Any]]:
    """
    Generate and persist personalized recommendations for a student.

    This is the primary entry point for Phase 5 recommendation generation.

    Pipeline:
      1. Generate candidates from existing Phase 2/3 data.
      2. Score each candidate using the weighted formula (scoring.py).
      3. Adapt difficulty for each candidate (difficulty.py).
      4. Persist Recommendation records with evidence.
      5. Return sorted list of recommendation dicts.

    Args:
        db:                  SQLAlchemy session.
        student_id:          Student UUID.
        max_recommendations: Maximum number of recommendations to create.
        weights:             Override scoring weights (defaults to Settings).
        expire_existing:     Expire pending recommendations before generating new ones.

    Returns:
        List of recommendation dicts (serialisable).
    """
    sid = uuid.UUID(str(student_id)) if not isinstance(student_id, uuid.UUID) else student_id

    # ── Expire pending ────────────────────────────────────────────────────
    if expire_existing:
        expired = expire_pending_recommendations(db, sid)
        logger.info("Expired %d pending recommendations for student %s", expired, sid)

    # ── Generate candidates ────────────────────────────────────────────────
    candidates = _generate_candidates(db, sid)
    if not candidates:
        logger.info("No candidates for student %s — returning empty list.", sid)
        return []

    # ── Learner context snapshot ───────────────────────────────────────────
    context_snapshot = _get_learner_context(db, sid)

    # ── Score and adapt each candidate ────────────────────────────────────
    scored: list[dict[str, Any]] = []

    for c in candidates:
        topic_id: uuid.UUID = c["topic_id"]

        # ML signal (optional — fails gracefully)
        ml_signal = _try_get_ml_signal(db, sid, topic_id)

        # Prerequisite score (Phase 5 lightweight version)
        from app.adaptive.learning_path import _get_prerequisite_mastery_score
        prereq_score = _get_prerequisite_mastery_score(db, sid, topic_id)

        # Recommendation scoring
        signals = ScoringSignals(
            gap_score=c["gap_score"],
            mastery_score=c["mastery_score"],
            recent_accuracy=c["recent_accuracy"],
            prerequisite_score=prereq_score,
            engagement_score=c["engagement_score"],
            ml_signal=ml_signal,
        )
        scoring_result = compute_recommendation_score(signals, weights)

        # Difficulty adaptation
        adapt_ctx = AdaptationContext(
            mastery_score=c["mastery_score"],
            recent_accuracy=c["recent_accuracy"],
            average_accuracy=c["mastery_score"],    # use mastery as proxy when avg unavailable
            retry_rate=0.0,
            gap_severity=c["gap_severity"],
            current_difficulty=mastery_to_default_difficulty(c["mastery_score"]),
            ml_prediction_class=None,               # class not available in this path
        )
        adapt_result = adapt_difficulty(adapt_ctx)

        # Priority
        priority = score_to_priority(scoring_result.recommendation_score)

        # Infer action type
        from app.adaptive.learning_path import _infer_action_type
        action_type = _infer_action_type(
            c["mastery_score"], c["gap_severity"], prereq_score
        )

        # Confidence estimate
        # NOTE: This is a heuristic estimate, NOT a calibrated probability.
        # It reflects how much evidence supports this recommendation.
        # Phase 8 (Explainability) will add calibrated confidence.
        evidence_count = sum([
            1 if c["gap_score"] > 0 else 0,
            1 if c["mastery_score"] < 0.65 else 0,
            1 if c["recent_accuracy"] < 0.65 else 0,
            1 if prereq_score < 0.80 else 0,
            1 if ml_signal is not None else 0,
        ])
        confidence = min(1.0, evidence_count / 5.0)

        # Persist Recommendation
        rec = create_recommendation(
            db,
            sid,
            recommendation_type=action_type,
            score=scoring_result.recommendation_score,
            confidence=confidence,
            topic_id=topic_id,
            priority=priority,
            context_snapshot={
                **context_snapshot,
                "topic_id": str(topic_id),
                "topic_title": c["topic_title"],   # store for learning path/study plan lookups
                "gap_severity": c["gap_severity"],
                "adapt_direction": adapt_result.direction,
                "ml_available": scoring_result.ml_available,
            },
        )

        # Persist evidence rows (for XAI — Phase 8 will add SHAP values)
        for order, (factor_name, factor_value) in enumerate(
            scoring_result.factor_contributions.items()
        ):
            weight = getattr(scoring_result.weights_used, factor_name.replace("_gap", "_readiness").replace("_signal", "_confidence"), None)
            add_recommendation_evidence(
                db, rec.id,
                factor_name=factor_name,
                factor_value=factor_value,
                factor_weight=weight,
                human_explanation=f"Factor: {factor_name} contributed {factor_value:.4f}",
                display_order=order,
            )

        scored.append({
            "recommendation_id": rec.id,
            "topic_id": topic_id,
            "topic_title": c["topic_title"],
            "action_type": action_type,
            "recommendation_score": scoring_result.recommendation_score,
            "priority": priority,
            "difficulty": adapt_result.recommended_difficulty,
            "mastery_score": c["mastery_score"],
            "gap_score": c["gap_score"],
            "gap_severity": c["gap_severity"],
            "confidence": confidence,
            "ml_available": scoring_result.ml_available,
            "adapt_direction": adapt_result.direction,
            "adapt_reason": adapt_result.reason,
            "status": "pending",
        })

    # ── Sort: priority ASC → score DESC → topic_id ASC ────────────────────
    scored.sort(key=lambda r: (
        r["priority"],
        -r["recommendation_score"],
        str(r["topic_id"]),
    ))
    scored = scored[:max_recommendations]

    db.commit()
    logger.info(
        "Generated %d recommendations for student %s",
        len(scored),
        sid,
    )
    return scored


# ─── Learning Path Entry Point ────────────────────────────────────────────────

def get_or_generate_learning_path(
    db: Session,
    student_id: str | uuid.UUID,
    *,
    max_items: int = _DEFAULT_MAX_PLAN_ITEMS,
) -> LearningPath:
    """
    Generate a learning path from the student's current pending recommendations.

    If no pending recommendations exist, generates them first.

    Returns:
        LearningPath (not persisted — path is derived from Recommendation records).
    """
    sid = uuid.UUID(str(student_id)) if not isinstance(student_id, uuid.UUID) else student_id

    recs = get_recommendations_for_student(db, sid, status="pending", limit=20)

    if not recs:
        logger.info("No pending recommendations — generating fresh set for %s", sid)
        scored_candidates = generate_recommendations(db, sid)
    else:
        # Build a topic_id → title lookup from the Topic table
        topic_ids = [r.topic_id for r in recs if r.topic_id is not None]
        topics_by_id: dict[str, str] = {}
        if topic_ids:
            topic_rows = db.query(Topic).filter(Topic.id.in_(topic_ids)).all()
            topics_by_id = {str(t.id): t.title for t in topic_rows}

        scored_candidates = [
            {
                "recommendation_id": r.id,
                "topic_id": r.topic_id,
                "topic_title": topics_by_id.get(str(r.topic_id), (r.context_snapshot or {}).get("topic_title", "Unknown Topic")),
                "recommendation_score": r.score,
                "priority": r.priority,
                "difficulty": (r.context_snapshot or {}).get("difficulty", "beginner"),
                "mastery_score": (r.context_snapshot or {}).get("mastery_score", 0.0),
                "gap_score": (r.context_snapshot or {}).get("gap_score", 0.0),
                "gap_severity": (r.context_snapshot or {}).get("gap_severity", "none"),
                "action_type": r.recommendation_type,
            }
            for r in recs
            if r.topic_id is not None
        ]

    return generate_learning_path(db, sid, scored_candidates, max_items=max_items)


# ─── Study Plan Entry Point ───────────────────────────────────────────────────

def get_or_generate_study_plan(
    db: Session,
    student_id: str | uuid.UUID,
    *,
    max_items: int = _DEFAULT_MAX_PLAN_ITEMS,
    plan_date: date | None = None,
) -> StudyPlanSummary:
    """
    Generate a personalised study plan from pending recommendations.

    If no pending recommendations exist, generates them first.
    Always expires and replaces the current active plan.

    Returns:
        StudyPlanSummary.
    """
    sid = uuid.UUID(str(student_id)) if not isinstance(student_id, uuid.UUID) else student_id

    recs = get_recommendations_for_student(db, sid, status="pending", limit=20)

    if not recs:
        logger.info("No pending recs for study plan — generating for %s", sid)
        candidates = generate_recommendations(db, sid)
    else:
        # Build a topic_id → title lookup from the Topic table
        topic_ids = [r.topic_id for r in recs if r.topic_id is not None]
        topics_by_id: dict[str, str] = {}
        if topic_ids:
            topic_rows = db.query(Topic).filter(Topic.id.in_(topic_ids)).all()
            topics_by_id = {str(t.id): t.title for t in topic_rows}

        candidates = [
            {
                "recommendation_id": r.id,
                "topic_id": r.topic_id,
                "topic_title": topics_by_id.get(str(r.topic_id), (r.context_snapshot or {}).get("topic_title", "Unknown Topic")),
                "recommendation_score": r.score,
                "priority": r.priority,
                "difficulty": (r.context_snapshot or {}).get("difficulty", "beginner"),
                "mastery_score": (r.context_snapshot or {}).get("mastery_score", 0.0),
                "gap_score": (r.context_snapshot or {}).get("gap_score", 0.0),
                "gap_severity": (r.context_snapshot or {}).get("gap_severity", "none"),
                "action_type": r.recommendation_type,
            }
            for r in recs
            if r.topic_id is not None
        ]

    # Sort candidates before passing to study plan generator
    candidates.sort(key=lambda c: (
        c.get("priority", 5),
        -c.get("recommendation_score", 0.0),
        str(c.get("topic_id", "")),
    ))

    return generate_study_plan(
        db,
        sid,
        candidates,
        max_items=max_items,
        plan_date=plan_date,
        expire_previous=True,
    )
