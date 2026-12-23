"""
Pydantic v2 schemas for Phase 5 — Adaptive Learning Engine API.

TERMINOLOGY contract (mirroring Phase 4):
  recommendation_score  — composite score [0,1] from adaptive/scoring.py
  model_probability     — raw ML softmax output (Phase 4, not used here directly)
  confidence            — heuristic evidence-based estimate [0,1]
  priority              — integer 1-5 (1 = highest urgency)
  difficulty            — "beginner" | "intermediate" | "advanced"
"""
from __future__ import annotations

import uuid
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


# ─── Request Schemas ─────────────────────────────────────────────────────────

class GenerateRecommendationRequest(BaseModel):
    """Request body for POST /students/me/recommendations/generate."""

    max_recommendations: int = Field(
        default=10,
        ge=1,
        le=20,
        description="Maximum number of recommendations to generate.",
    )
    # Weight overrides — all optional.  Defaults are used when omitted.
    weight_gap_score: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Override weight for gap_score signal.",
    )
    weight_mastery_deficit: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Override weight for mastery_deficit signal.",
    )
    weight_accuracy_deficit: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Override weight for accuracy_deficit signal.",
    )

    model_config = {"json_schema_extra": {"example": {"max_recommendations": 5}}}


class GenerateStudyPlanRequest(BaseModel):
    """Request body for POST /students/me/study-plan/generate."""

    max_items: int = Field(
        default=8,
        ge=1,
        le=15,
        description="Maximum activities in the study plan.",
    )
    plan_date: date | None = Field(
        default=None,
        description="Date for the study plan (UTC). Defaults to today.",
    )
    plan_type: Literal["daily", "weekly"] = Field(
        default="daily",
        description="Study plan type.",
    )

    model_config = {"json_schema_extra": {"example": {"max_items": 8}}}


class UpdateRecommendationStatusRequest(BaseModel):
    """Request body for PATCH /students/me/recommendations/{id}."""

    status: Literal["accepted", "rejected", "completed", "expired"] = Field(
        description="New status for the recommendation.",
    )


class UpdateStudyPlanItemRequest(BaseModel):
    """Request body for PATCH /students/me/study-plan/items/{id}."""

    completed: bool = Field(description="Mark item as completed or not.")


# ─── Recommendation Schemas ───────────────────────────────────────────────────

class RecommendationEvidenceResponse(BaseModel):
    """A single evidence factor for a recommendation."""

    factor_name: str
    factor_value: float | None
    factor_weight: float | None
    human_explanation: str | None

    model_config = {"from_attributes": True}


class RecommendationResponse(BaseModel):
    """A single recommendation record."""

    id: uuid.UUID
    student_id: uuid.UUID
    topic_id: uuid.UUID | None
    topic_title: str | None = None
    recommendation_type: str = Field(
        description=(
            "Learning action: review_topic | practice | quiz | "
            "remedial_learning | advanced_learning"
        )
    )
    recommendation_score: float = Field(
        alias="score",
        description=(
            "Composite recommendation score [0, 1] from the adaptive scoring engine. "
            "Higher = more urgent. "
            "NOTE: This is NOT the ML model_probability."
        ),
    )
    confidence: float = Field(
        description=(
            "Heuristic evidence-strength estimate [0, 1]. "
            "NOTE: Not a calibrated probability. "
            "Phase 8 (Explainability) will add calibrated confidence."
        )
    )
    priority: int = Field(description="Priority 1 (highest) to 5 (lowest).")
    status: str
    context_snapshot: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime
    acted_on_at: datetime | None = None

    model_config = {"from_attributes": True, "populate_by_name": True}


class RecommendationListResponse(BaseModel):
    """Paginated recommendation list."""

    success: bool = True
    data: list[RecommendationResponse]
    total: int
    page: int
    page_size: int
    disclaimer: str = Field(
        default="SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS"
    )


# ─── Learning Path Schemas ────────────────────────────────────────────────────

class LearningPathItemResponse(BaseModel):
    """A single step in the adaptive learning path."""

    order_index: int
    topic_id: uuid.UUID
    topic_title: str
    action_type: str
    difficulty: str = Field(
        description="Difficulty level: beginner | intermediate | advanced"
    )
    priority: int
    recommendation_score: float = Field(
        description="Composite score [0,1]. Not an ML probability."
    )
    reason: str
    mastery_score: float
    recommendation_id: uuid.UUID | None = None


class LearningPathResponse(BaseModel):
    """The full adaptive learning path for a student."""

    success: bool = True
    student_id: uuid.UUID
    items: list[LearningPathItemResponse]
    total_items: int
    generated_at: str
    disclaimer: str = Field(
        default="SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS"
    )


# ─── Study Plan Schemas ───────────────────────────────────────────────────────

class StudyPlanItemResponse(BaseModel):
    """A single activity in the study plan."""

    id: uuid.UUID
    order_index: int
    topic_id: uuid.UUID | None
    topic_title: str | None = None   # enriched by API endpoint (not in ORM)
    activity_type: str
    duration_minutes: int = Field(
        description=(
            "Estimated duration in minutes. "
            "Derived from Topic.estimated_minutes — not validated."
        )
    )
    reason: str | None
    completed: bool
    completed_at: datetime | None = None

    model_config = {"from_attributes": True}


class StudyPlanResponse(BaseModel):
    """A personalised study plan."""

    success: bool = True
    plan_id: uuid.UUID
    student_id: uuid.UUID
    plan_date: date
    plan_type: str
    total_minutes: int = Field(
        description=(
            "Estimated total study time in minutes. "
            "Sum of item durations — not a validated prediction."
        )
    )
    status: str
    items: list[dict[str, Any]]
    generated_at: str
    disclaimer: str = Field(
        default="SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS"
    )


class StudyPlanDbResponse(BaseModel):
    """ORM-backed study plan response (for GET endpoints)."""

    id: uuid.UUID
    student_id: uuid.UUID
    plan_date: date
    plan_type: str
    total_minutes: int
    status: str
    created_at: datetime
    items: list[StudyPlanItemResponse] = Field(default_factory=list)

    model_config = {"from_attributes": True}
