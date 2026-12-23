"""
Phase 8 — Explainability API Router.

Endpoints:
  GET  /api/v1/explain/students/me/knowledge-gaps/{topic_id}
  GET  /api/v1/explain/students/me/recommendations/{recommendation_id}
  POST /api/v1/explain/students/me/prediction
  GET  /api/v1/explain/students/me/learning-path/{topic_id}
  GET  /api/v1/explain/students/me/difficulty
  GET  /api/v1/explain/teacher/students/{student_id}/knowledge-gaps/{topic_id}
  GET  /api/v1/explain/teacher/students/{student_id}/recommendations/{recommendation_id}

RBAC:
  - Student: can only explain their own data.
  - Teacher: can explain any student's data (via existing teacher auth).
  - No student can access another student's explanations.

SECURITY:
  - No internal IDs, model paths, secrets, or stack traces are exposed.
  - LLM rephrasing (when enabled) receives only the structured explanation.
  - Retrieved from the same DB session as the calling user's session.
"""
from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.exceptions import ForbiddenException, NotFoundException
from app.dependencies import require_student, require_teacher
from app.models.models import KnowledgeGap, Recommendation, StudentTopicMastery, Topic
from app.models import User
from app.repositories.knowledge_gap_repository import get_active_gaps_for_student
from app.repositories.recommendation_repository import get_recommendation_by_id
from app.repositories.student_repository import get_student_by_user_id

from app.explainability import service as expl_service
from app.explainability.schemas import (
    DifficultyExplanationResponse,
    KnowledgeGapExplanationResponse,
    LearningPathItemExplanationResponse,
    PredictionExplanationRequest,
    PredictionExplanationResponse,
    RecommendationExplanationResponse,
    StudyPlanItemExplanationResponse,
)

router = APIRouter(prefix="/explain", tags=["Phase 8 — Explainability"])


# ─── Helpers ──────────────────────────────────────────────────────────────────

def _get_student_or_404(db: Session, user_id: uuid.UUID):
    student = get_student_by_user_id(db, user_id)
    if not student:
        raise NotFoundException("Student profile not found")
    return student


def _get_topic_or_404(db: Session, topic_id: uuid.UUID):
    topic = db.query(Topic).filter(Topic.id == topic_id).first()
    if not topic:
        raise NotFoundException("Topic", f"Topic {topic_id} not found")
    return topic


def _get_gap_or_404(db: Session, student_id: uuid.UUID, topic_id: uuid.UUID) -> KnowledgeGap:
    gap = (
        db.query(KnowledgeGap)
        .filter(
            KnowledgeGap.student_id == student_id,
            KnowledgeGap.topic_id == topic_id,
            KnowledgeGap.is_active == True,
        )
        .first()
    )
    if not gap:
        raise NotFoundException(
            "KnowledgeGap",
            f"No active knowledge gap found for this topic."
        )
    return gap


# ─── Student Knowledge-Gap Explanation ───────────────────────────────────────

@router.get(
    "/students/me/knowledge-gaps/{topic_id}",
    response_model=KnowledgeGapExplanationResponse,
    summary="Explain knowledge gap detection for own topic",
    description=(
        "Returns a structured explanation of why a knowledge gap was detected "
        "for this topic, based on Phase 3 signals. "
        "No causal claims are made."
    ),
)
def explain_own_knowledge_gap(
    topic_id: uuid.UUID,
    current_user: Annotated[User, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    student = _get_student_or_404(db, current_user.id)
    topic = _get_topic_or_404(db, topic_id)
    gap = _get_gap_or_404(db, student.id, topic_id)

    # Column is named 'evidence' in the KnowledgeGap model (not 'evidence_data')
    evidence = gap.evidence or {}
    result = expl_service.explain_knowledge_gap(
        gap_score=float(gap.gap_score),
        severity=gap.severity,
        priority=gap.priority,
        evidence=evidence,
        topic_name=topic.title,
    )
    return result


# ─── Student Recommendation Explanation ──────────────────────────────────────

@router.get(
    "/students/me/recommendations/{recommendation_id}",
    response_model=RecommendationExplanationResponse,
    summary="Explain a recommendation for current student",
    description=(
        "Returns a structured explanation of the recommendation score "
        "using Phase 5 scoring formula weights and signals."
    ),
)
def explain_own_recommendation(
    recommendation_id: uuid.UUID,
    current_user: Annotated[User, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    from app.adaptive.scoring import ScoringSignals, ScoringWeights, compute_recommendation_score
    from app.config import get_settings

    student = _get_student_or_404(db, current_user.id)
    rec = get_recommendation_by_id(db, recommendation_id)
    if not rec:
        raise NotFoundException("Recommendation", f"Recommendation {recommendation_id} not found")
    if rec.student_id != student.id:
        raise ForbiddenException("You can only view explanations for your own recommendations")

    topic = db.query(Topic).filter(Topic.id == rec.topic_id).first()
    topic_name = topic.title if topic else "Unknown Topic"

    # Reconstruct signals from stored context_snapshot
    ctx = rec.context_snapshot or {}
    mastery = db.query(StudentTopicMastery).filter(
        StudentTopicMastery.student_id == student.id,
        StudentTopicMastery.topic_id == rec.topic_id,
    ).first()

    mastery_score = mastery.mastery_score if mastery else 0.0

    # Retrieve gap data
    gap = (
        db.query(KnowledgeGap)
        .filter(
            KnowledgeGap.student_id == student.id,
            KnowledgeGap.topic_id == rec.topic_id,
        )
        .first()
    )
    gap_score = float(gap.gap_score) if gap else 0.0

    s = get_settings()
    signals = ScoringSignals(
        gap_score=gap_score,
        mastery_score=mastery_score,
        recent_accuracy=ctx.get("recent_accuracy", 0.0),
        prerequisite_score=ctx.get("prerequisite_score", 1.0),
        engagement_score=ctx.get("engagement_score", 0.5),
        ml_signal=ctx.get("ml_signal"),
    )
    weights = ScoringWeights(
        gap_score=s.rec_weight_gap_score,
        mastery_deficit=s.rec_weight_mastery_deficit,
        accuracy_deficit=s.rec_weight_accuracy_deficit,
        prerequisite_readiness=s.rec_weight_prereq_readiness,
        engagement=s.rec_weight_engagement,
        ml_signal=s.rec_weight_ml_confidence,
    )
    scoring_result = compute_recommendation_score(signals, weights)

    result = expl_service.explain_recommendation(
        recommendation_score=scoring_result.recommendation_score,
        factor_contributions=scoring_result.factor_contributions,
        weights_used=scoring_result.weights_used,
        signals=signals,
        ml_available=scoring_result.ml_available,
        topic_name=topic_name,
        recommendation_id=str(recommendation_id),
    )
    return result


# ─── Student ML Prediction Explanation ───────────────────────────────────────

@router.post(
    "/students/me/prediction",
    response_model=PredictionExplanationResponse,
    summary="Explain an ML prediction for current student",
    description=(
        "Generates a SHAP or feature-evidence explanation for an ML prediction. "
        "Does not retrain or alter the model. "
        "method field indicates which explainer was used."
    ),
)
def explain_own_prediction(
    request: PredictionExplanationRequest,
    current_user: Annotated[User, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    from app.ml.dataset import TASK_MASTERY_CLASSIFICATION
    from app.ml.feature_engineering import FEATURE_COLUMNS, extract_features_for_student_topic
    from app.ml.persistence import load_model, model_exists
    from app.ml.prediction import predict_for_student_topic

    student = _get_student_or_404(db, current_user.id)
    topic = _get_topic_or_404(db, request.topic_id)

    model_name = request.model_name
    task = request.task

    if not model_exists(task, model_name):
        raise NotFoundException(
            "MLModel",
            f"No trained model found for task='{task}' model='{model_name}'. "
            "Train the model via /api/v1/ml/train first."
        )

    # Run prediction (read-only; does NOT persist)
    pred_result = predict_for_student_topic(
        db=db,
        student_id=student.id,
        topic_id=request.topic_id,
        task=task,
        model_name=model_name,
    )

    # Load estimator for SHAP
    try:
        estimator, metadata = load_model(task, model_name)
        feature_cols = metadata.get("feature_columns", FEATURE_COLUMNS)
    except Exception:
        estimator = None
        feature_cols = FEATURE_COLUMNS
        metadata = {}

    result = expl_service.explain_prediction(
        estimator=estimator,
        feature_values=pred_result.feature_values,
        feature_names=feature_cols,
        predicted_class=pred_result.predicted_class,
        class_probabilities=pred_result.class_probabilities,
        model_name=pred_result.model_name,
        model_version=pred_result.model_version,
        task=pred_result.task,
    )
    return result


# ─── Student Difficulty Explanation ──────────────────────────────────────────

@router.get(
    "/students/me/difficulty",
    response_model=DifficultyExplanationResponse,
    summary="Explain difficulty adaptation for current student on a topic",
    description=(
        "Returns a structured explanation of the difficulty adaptation decision "
        "using Phase 5 rules."
    ),
)
def explain_own_difficulty(
    topic_id: uuid.UUID = Query(..., description="Topic to explain difficulty for"),
    current_user: Annotated[User, Depends(require_student)] = None,
    db: Annotated[Session, Depends(get_db)] = None,
) -> dict:
    from app.adaptive.difficulty import AdaptationContext, adapt_difficulty

    student = _get_student_or_404(db, current_user.id)
    topic = _get_topic_or_404(db, topic_id)

    mastery = db.query(StudentTopicMastery).filter(
        StudentTopicMastery.student_id == student.id,
        StudentTopicMastery.topic_id == topic_id,
    ).first()

    gap = db.query(KnowledgeGap).filter(
        KnowledgeGap.student_id == student.id,
        KnowledgeGap.topic_id == topic_id,
        KnowledgeGap.is_active == True,
    ).first()

    mastery_score = mastery.mastery_score if mastery else 0.0
    gap_severity = gap.severity if gap else "none"

    from app.analytics.engine import compute_performance_features
    perf = compute_performance_features(db, str(student.id), str(topic_id))

    current_difficulty = mastery.mastery_level if mastery else "beginner"
    if current_difficulty in ("not_started", None):
        current_difficulty = "beginner"
    # Map mastery_level to difficulty levels
    level_map = {
        "not_started": "beginner",
        "beginner": "beginner",
        "intermediate": "intermediate",
        "advanced": "advanced",
        "mastered": "advanced",
    }
    current_difficulty = level_map.get(current_difficulty, "beginner")

    context = AdaptationContext(
        mastery_score=mastery_score,
        recent_accuracy=perf.get("recent_accuracy", 0.0),
        average_accuracy=perf.get("average_accuracy", 0.0),
        retry_rate=perf.get("retry_rate", 0.0),
        gap_severity=gap_severity,
        current_difficulty=current_difficulty,
    )
    result = adapt_difficulty(context)
    explanation = expl_service.explain_difficulty(context, result)
    return explanation


# ─── Student Learning Path Item Explanation ───────────────────────────────────

@router.get(
    "/students/me/learning-path/{topic_id}",
    response_model=LearningPathItemExplanationResponse,
    summary="Explain a topic's position in the learning path",
    description=(
        "Returns a structured explanation of why this topic appears in the "
        "learning path at its current position, using Phase 5 ordering rules."
    ),
)
def explain_own_learning_path_item(
    topic_id: uuid.UUID,
    current_user: Annotated[User, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    from app.adaptive.engine import get_or_generate_learning_path

    student = _get_student_or_404(db, current_user.id)
    topic = _get_topic_or_404(db, topic_id)

    path = get_or_generate_learning_path(db, student.id)
    item = next(
        (i for i in path.items if str(i.topic_id) == str(topic_id)),
        None,
    )
    if not item:
        raise NotFoundException(
            "LearningPathItem",
            f"Topic '{topic.title}' is not currently in your learning path."
        )

    explanation = expl_service.explain_learning_path_item(item)
    return explanation


# ─── Teacher: Student Knowledge-Gap Explanation ───────────────────────────────

@router.get(
    "/teacher/students/{student_id}/knowledge-gaps/{topic_id}",
    response_model=KnowledgeGapExplanationResponse,
    summary="[Teacher] Explain knowledge gap for a student",
)
def explain_student_knowledge_gap(
    student_id: uuid.UUID,
    topic_id: uuid.UUID,
    current_user: Annotated[User, Depends(require_teacher)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    from app.models.models import Student
    student = db.query(Student).filter(Student.id == student_id).first()
    if not student:
        raise NotFoundException("Student", f"Student {student_id} not found")

    topic = _get_topic_or_404(db, topic_id)
    gap = _get_gap_or_404(db, student_id, topic_id)

    # Column is named 'evidence' in the KnowledgeGap model (not 'evidence_data')
    evidence = gap.evidence or {}
    result = expl_service.explain_knowledge_gap(
        gap_score=float(gap.gap_score),
        severity=gap.severity,
        priority=gap.priority,
        evidence=evidence,
        topic_name=topic.title,
    )
    return result


# ─── Teacher: Student Recommendation Explanation ──────────────────────────────

@router.get(
    "/teacher/students/{student_id}/recommendations/{recommendation_id}",
    response_model=RecommendationExplanationResponse,
    summary="[Teacher] Explain a recommendation for a student",
)
def explain_student_recommendation(
    student_id: uuid.UUID,
    recommendation_id: uuid.UUID,
    current_user: Annotated[User, Depends(require_teacher)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    from app.adaptive.scoring import ScoringSignals, ScoringWeights, compute_recommendation_score
    from app.config import get_settings
    from app.models.models import Student

    student = db.query(Student).filter(Student.id == student_id).first()
    if not student:
        raise NotFoundException("Student", f"Student {student_id} not found")

    rec = get_recommendation_by_id(db, recommendation_id)
    if not rec or rec.student_id != student_id:
        raise NotFoundException("Recommendation", f"Recommendation not found for this student")

    topic = db.query(Topic).filter(Topic.id == rec.topic_id).first()
    topic_name = topic.title if topic else "Unknown Topic"

    ctx = rec.context_snapshot or {}
    mastery = db.query(StudentTopicMastery).filter(
        StudentTopicMastery.student_id == student_id,
        StudentTopicMastery.topic_id == rec.topic_id,
    ).first()
    mastery_score = mastery.mastery_score if mastery else 0.0

    gap = db.query(KnowledgeGap).filter(
        KnowledgeGap.student_id == student_id,
        KnowledgeGap.topic_id == rec.topic_id,
    ).first()
    gap_score = float(gap.gap_score) if gap else 0.0

    s = get_settings()
    signals = ScoringSignals(
        gap_score=gap_score,
        mastery_score=mastery_score,
        recent_accuracy=ctx.get("recent_accuracy", 0.0),
        prerequisite_score=ctx.get("prerequisite_score", 1.0),
        engagement_score=ctx.get("engagement_score", 0.5),
        ml_signal=ctx.get("ml_signal"),
    )
    weights = ScoringWeights(
        gap_score=s.rec_weight_gap_score,
        mastery_deficit=s.rec_weight_mastery_deficit,
        accuracy_deficit=s.rec_weight_accuracy_deficit,
        prerequisite_readiness=s.rec_weight_prereq_readiness,
        engagement=s.rec_weight_engagement,
        ml_signal=s.rec_weight_ml_confidence,
    )
    scoring_result = compute_recommendation_score(signals, weights)

    result = expl_service.explain_recommendation(
        recommendation_score=scoring_result.recommendation_score,
        factor_contributions=scoring_result.factor_contributions,
        weights_used=scoring_result.weights_used,
        signals=signals,
        ml_available=scoring_result.ml_available,
        topic_name=topic_name,
        recommendation_id=str(recommendation_id),
    )
    return result
