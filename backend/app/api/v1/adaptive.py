"""
Adaptive Engine API — Phase 5.
Endpoints:
  GET  /api/v1/students/me/recommendations
  POST /api/v1/students/me/recommendations/generate
  PATCH /api/v1/students/me/recommendations/{id}

  GET  /api/v1/students/me/learning-path
  POST /api/v1/students/me/learning-path/generate

  GET  /api/v1/students/me/study-plan
  POST /api/v1/students/me/study-plan/generate
  PATCH /api/v1/students/me/study-plan/items/{id}

  GET  /api/v1/teacher/students/{student_id}/recommendations
  GET  /api/v1/teacher/students/{student_id}/study-plan
"""
from __future__ import annotations

import uuid
from typing import Annotated

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.adaptive.engine import (
    generate_recommendations,
    get_or_generate_learning_path,
    get_or_generate_study_plan,
)
from app.adaptive.scoring import ScoringWeights
from app.core.database import get_db
from app.core.exceptions import ForbiddenException, NotFoundException
from app.dependencies import pagination_params, require_student, require_teacher
from app.models.models import Student
from app.repositories.recommendation_repository import (
    get_recommendation_by_id,
    get_recommendations_for_student,
    update_recommendation_status,
)
from app.repositories.student_repository import get_student_by_user_id
from app.repositories.study_plan_repository import (
    get_active_study_plan,
    get_plan_item_by_id,
    update_plan_item_completed,
)
from app.schemas.adaptive import (
    GenerateRecommendationRequest,
    GenerateStudyPlanRequest,
    LearningPathItemResponse,
    LearningPathResponse,
    RecommendationListResponse,
    RecommendationResponse,
    StudyPlanDbResponse,
    StudyPlanItemResponse,
    StudyPlanResponse,
    UpdateRecommendationStatusRequest,
    UpdateStudyPlanItemRequest,
)


# ─── Routers ─────────────────────────────────────────────────────────────────
student_router = APIRouter(
    prefix="/students/me",
    tags=["adaptive-student"],
)

teacher_router = APIRouter(
    prefix="/teacher/students",
    tags=["adaptive-teacher"],
)


# ─── Helper ──────────────────────────────────────────────────────────────────

def _resolve_student(db: Session, user) -> Student:
    """Resolve a User → Student.  Raises 404 if profile missing."""
    student = get_student_by_user_id(db, user.id)
    if not student:
        raise NotFoundException("Student", "Student profile not found")
    return student


def _enrich_recommendations(db: Session, recs: list) -> list[RecommendationResponse]:
    """Enrich recommendation records with topic_title."""
    from app.models.models import Topic as TopicModel

    topic_ids = [r.topic_id for r in recs if r.topic_id is not None]
    topics_by_id: dict[str, str] = {}
    if topic_ids:
        topic_rows = db.query(TopicModel).filter(TopicModel.id.in_(topic_ids)).all()
        topics_by_id = {str(t.id): t.title for t in topic_rows}

    result = []
    for r in recs:
        resp = RecommendationResponse.model_validate(r)
        if r.topic_id:
            title = topics_by_id.get(str(r.topic_id)) or (r.context_snapshot or {}).get("topic_title")
            resp.topic_title = title
        result.append(resp)
    return result


# ─── Recommendation Endpoints (Student) ──────────────────────────────────────

@student_router.get(
    "/recommendations",
    response_model=RecommendationListResponse,
    summary="List my recommendations",
    description=(
        "Returns the authenticated student's recommendations ordered by "
        "priority (1 = highest), then recommendation_score descending. "
        "NOTE: recommendation_score is the adaptive composite score — "
        "it is NOT the ML model probability."
    ),
)
def list_my_recommendations(
    current_user: Annotated[object, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
    status: str | None = Query(None, description="Filter by status: pending|accepted|rejected|completed|expired"),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=50),
) -> RecommendationListResponse:
    student = _resolve_student(db, current_user)

    all_recs = get_recommendations_for_student(
        db, student.id,
        status=status,
        limit=page_size,
        offset=(page - 1) * page_size,
    )

    return RecommendationListResponse(
        data=_enrich_recommendations(db, all_recs),
        total=len(all_recs),
        page=page,
        page_size=page_size,
    )


@student_router.post(
    "/recommendations/generate",
    response_model=RecommendationListResponse,
    status_code=200,
    summary="Generate personalised recommendations",
    description=(
        "Runs the adaptive engine to generate fresh recommendations. "
        "Expires all pending recommendations before generating new ones. "
        "Uses mastery, knowledge gaps, engagement, and ML signals (if available)."
    ),
)
def generate_my_recommendations(
    request: GenerateRecommendationRequest,
    current_user: Annotated[object, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
) -> RecommendationListResponse:
    student = _resolve_student(db, current_user)

    # Build weight override if any field was supplied
    weights = None
    if any([
        request.weight_gap_score is not None,
        request.weight_mastery_deficit is not None,
        request.weight_accuracy_deficit is not None,
    ]):
        from app.config import get_settings
        s = get_settings()
        weights = ScoringWeights(
            gap_score=request.weight_gap_score or s.rec_weight_gap_score,
            mastery_deficit=request.weight_mastery_deficit or s.rec_weight_mastery_deficit,
            accuracy_deficit=request.weight_accuracy_deficit or s.rec_weight_accuracy_deficit,
            prerequisite_readiness=s.rec_weight_prereq_readiness,
            engagement=s.rec_weight_engagement,
            ml_signal=s.rec_weight_ml_confidence,
        )

    recs = generate_recommendations(
        db,
        student.id,
        max_recommendations=request.max_recommendations,
        weights=weights,
        expire_existing=True,
    )

    # Fetch persisted records to return full ORM-backed responses
    persisted = get_recommendations_for_student(db, student.id, status="pending")

    return RecommendationListResponse(
        data=_enrich_recommendations(db, persisted),
        total=len(persisted),
        page=1,
        page_size=len(persisted),
    )


@student_router.patch(
    "/recommendations/{recommendation_id}",
    response_model=dict,
    summary="Update recommendation status",
    description=(
        "Allows a student to mark a recommendation as accepted, rejected, "
        "completed, or expired. Students can only update their own recommendations."
    ),
)
def update_my_recommendation(
    recommendation_id: uuid.UUID,
    request: UpdateRecommendationStatusRequest,
    current_user: Annotated[object, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    student = _resolve_student(db, current_user)

    rec = get_recommendation_by_id(db, recommendation_id)
    if not rec:
        raise NotFoundException("Recommendation")
    if rec.student_id != student.id:
        raise ForbiddenException("Access to another student's recommendation is not allowed.")

    updated = update_recommendation_status(db, rec, request.status)
    db.commit()

    return {
        "success": True,
        "message": f"Recommendation status updated to '{request.status}'.",
        "recommendation_id": str(recommendation_id),
        "new_status": updated.status,
    }


# ─── Learning Path Endpoints (Student) ───────────────────────────────────────

@student_router.get(
    "/learning-path",
    response_model=LearningPathResponse,
    summary="Get my adaptive learning path",
    description=(
        "Returns an ordered adaptive learning path derived from the student's "
        "pending recommendations.  If none exist, generates fresh recommendations first."
    ),
)
def get_my_learning_path(
    current_user: Annotated[object, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
    max_items: int = Query(10, ge=1, le=20),
) -> LearningPathResponse:
    student = _resolve_student(db, current_user)

    path = get_or_generate_learning_path(db, student.id, max_items=max_items)

    return LearningPathResponse(
        student_id=path.student_id,
        items=[
            LearningPathItemResponse(
                order_index=item.order_index,
                topic_id=item.topic_id,
                topic_title=item.topic_title,
                action_type=item.action_type,
                difficulty=item.difficulty,
                priority=item.priority,
                recommendation_score=item.recommendation_score,
                reason=item.reason,
                mastery_score=item.mastery_score,
                recommendation_id=item.recommendation_id,
            )
            for item in path.items
        ],
        total_items=path.total_items,
        generated_at=path.generated_at,
    )


@student_router.post(
    "/learning-path/generate",
    response_model=LearningPathResponse,
    summary="Regenerate my adaptive learning path",
    description=(
        "Regenerates recommendations and returns a fresh adaptive learning path."
    ),
)
def generate_my_learning_path(
    current_user: Annotated[object, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
    max_items: int = Query(10, ge=1, le=20),
) -> LearningPathResponse:
    student = _resolve_student(db, current_user)

    # Force regeneration
    generate_recommendations(db, student.id)
    path = get_or_generate_learning_path(db, student.id, max_items=max_items)

    return LearningPathResponse(
        student_id=path.student_id,
        items=[
            LearningPathItemResponse(
                order_index=item.order_index,
                topic_id=item.topic_id,
                topic_title=item.topic_title,
                action_type=item.action_type,
                difficulty=item.difficulty,
                priority=item.priority,
                recommendation_score=item.recommendation_score,
                reason=item.reason,
                mastery_score=item.mastery_score,
                recommendation_id=item.recommendation_id,
            )
            for item in path.items
        ],
        total_items=path.total_items,
        generated_at=path.generated_at,
    )


# ─── Study Plan Endpoints (Student) ──────────────────────────────────────────

@student_router.get(
    "/study-plan",
    response_model=StudyPlanDbResponse,
    summary="Get my active study plan",
    description="Returns the student's current active study plan with topic titles.",
)
def get_my_study_plan(
    current_user: Annotated[object, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
) -> StudyPlanDbResponse:
    from app.models.models import Topic as TopicModel

    student = _resolve_student(db, current_user)

    plan = get_active_study_plan(db, student.id)
    if not plan:
        raise NotFoundException("StudyPlan", "No active study plan found. Use POST /study-plan/generate to create one.")

    # Build topic title lookup for all items
    topic_ids = [item.topic_id for item in plan.items if item.topic_id is not None]
    topics_by_id: dict[str, str] = {}
    if topic_ids:
        topic_rows = db.query(TopicModel).filter(TopicModel.id.in_(topic_ids)).all()
        topics_by_id = {str(t.id): t.title for t in topic_rows}

    # Build enriched response
    plan_data = StudyPlanDbResponse.model_validate(plan)
    for item in plan_data.items:
        if item.topic_id and not getattr(item, "topic_title", None):
            item.topic_title = topics_by_id.get(str(item.topic_id), "Unknown Topic")

    return plan_data


@student_router.post(
    "/study-plan/generate",
    response_model=StudyPlanResponse,
    status_code=200,
    summary="Generate personalised study plan",
    description=(
        "Generates a fresh personalised study plan, expiring the current active plan. "
        "Derives activities from current recommendations (generating them first if needed)."
    ),
)
def generate_my_study_plan(
    request: GenerateStudyPlanRequest,
    current_user: Annotated[object, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
) -> StudyPlanResponse:
    student = _resolve_student(db, current_user)

    summary = get_or_generate_study_plan(
        db,
        student.id,
        max_items=request.max_items,
        plan_date=request.plan_date,
    )

    return StudyPlanResponse(
        plan_id=summary.plan_id,
        student_id=summary.student_id,
        plan_date=summary.plan_date,
        plan_type=summary.plan_type,
        total_minutes=summary.total_minutes,
        status=summary.status,
        items=summary.items,
        generated_at=summary.generated_at,
    )


@student_router.patch(
    "/study-plan/items/{item_id}",
    response_model=dict,
    summary="Mark a study plan item as completed",
    description="Students can mark their own study plan items as completed or not.",
)
def update_study_plan_item(
    item_id: uuid.UUID,
    request: UpdateStudyPlanItemRequest,
    current_user: Annotated[object, Depends(require_student)],
    db: Annotated[Session, Depends(get_db)],
) -> dict:
    student = _resolve_student(db, current_user)

    item = get_plan_item_by_id(db, item_id)
    if not item:
        raise NotFoundException("StudyPlanItem")

    # Verify ownership via plan → student
    from app.repositories.study_plan_repository import get_study_plan_by_id
    plan = get_study_plan_by_id(db, item.plan_id)
    if not plan or plan.student_id != student.id:
        raise ForbiddenException("Access to another student's study plan item is not allowed.")

    updated = update_plan_item_completed(db, item, request.completed)
    db.commit()

    return {
        "success": True,
        "item_id": str(item_id),
        "completed": updated.completed,
        "message": "Study plan item updated.",
    }


# ─── Teacher Endpoints ────────────────────────────────────────────────────────

@teacher_router.get(
    "/{student_id}/recommendations",
    response_model=RecommendationListResponse,
    summary="View a student's recommendations (teacher)",
    description="Allows a teacher to view any student's recommendations.",
)
def get_student_recommendations_teacher(
    student_id: uuid.UUID,
    current_user: Annotated[object, Depends(require_teacher)],
    db: Annotated[Session, Depends(get_db)],
    status: str | None = Query(None),
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=50),
) -> RecommendationListResponse:
    # Verify student exists
    student = db.query(Student).filter(Student.id == student_id).first()
    if not student:
        raise NotFoundException("Student")

    recs = get_recommendations_for_student(
        db, student_id,
        status=status,
        limit=page_size,
        offset=(page - 1) * page_size,
    )

    return RecommendationListResponse(
        data=_enrich_recommendations(db, recs),
        total=len(recs),
        page=page,
        page_size=page_size,
    )


@teacher_router.get(
    "/{student_id}/study-plan",
    response_model=StudyPlanDbResponse,
    summary="View a student's active study plan (teacher)",
    description="Allows a teacher to view any student's active study plan.",
)
def get_student_study_plan_teacher(
    student_id: uuid.UUID,
    current_user: Annotated[object, Depends(require_teacher)],
    db: Annotated[Session, Depends(get_db)],
) -> StudyPlanDbResponse:
    from app.models.models import Topic as TopicModel

    student = db.query(Student).filter(Student.id == student_id).first()
    if not student:
        raise NotFoundException("Student")

    plan = get_active_study_plan(db, student_id)
    if not plan:
        raise NotFoundException("StudyPlan", "No active study plan found for this student.")

    # Enrich items with topic titles
    topic_ids = [item.topic_id for item in plan.items if item.topic_id is not None]
    topics_by_id: dict[str, str] = {}
    if topic_ids:
        topic_rows = db.query(TopicModel).filter(TopicModel.id.in_(topic_ids)).all()
        topics_by_id = {str(t.id): t.title for t in topic_rows}

    plan_data = StudyPlanDbResponse.model_validate(plan)
    for item in plan_data.items:
        if item.topic_id and not getattr(item, "topic_title", None):
            item.topic_title = topics_by_id.get(str(item.topic_id), "Unknown Topic")

    return plan_data
