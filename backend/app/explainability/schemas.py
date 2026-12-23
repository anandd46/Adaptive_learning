"""
Phase 8 — Explainability Schemas (Pydantic v2).

These schemas define the API request/response shapes.
Student-facing schemas omit internal IDs and implementation details.

DESIGN:
  - Student schemas: simplified, no model paths, no stack traces.
  - Teacher schemas: same as student for explanation detail level.
  - Admin schemas: full structured output (for debug/research).

All schemas are annotated with examples for OpenAPI documentation.
"""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal
from uuid import UUID

from pydantic import BaseModel, Field


# ─── Shared Sub-Schemas ───────────────────────────────────────────────────────

class ContributingFactorSchema(BaseModel):
    """A single signal contributing to a score/decision."""
    feature: str = Field(..., description="Machine-readable feature name")
    display_name: str = Field(..., description="Human-readable label")
    value: float = Field(..., description="Actual feature value")
    direction: Literal["positive", "negative", "neutral"] = Field(
        ..., description="Whether this factor increased or decreased the score"
    )
    contribution: float = Field(..., description="Numerical contribution to the score")
    weight: float | None = Field(None, description="Formula weight (if applicable)")
    normalized_value: float | None = Field(None, description="Normalized value (if applicable)")
    description: str = Field("", description="Human-readable description of this factor")


class ExplanationEvidenceSchema(BaseModel):
    """One piece of evidence backing an explanation."""
    evidence_type: str = Field(..., description="Phase layer source (e.g. MASTERY, ML_MODEL)")
    source: str = Field(..., description="Specific component source")
    feature: str = Field(..., description="Feature this evidence relates to")
    value: Any = Field(..., description="Observed value")
    description: str = Field(..., description="What this evidence means")
    timestamp: datetime | None = Field(None, description="When recorded")


class ExplanationConfidenceSchema(BaseModel):
    """Quality of the explanation (NOT model probability)."""
    evidence_strength: Literal["HIGH", "MEDIUM", "LOW", "INSUFFICIENT"] = Field(
        ..., description="Evidence quality grade"
    )
    signal_count: int = Field(..., description="Number of contributing signals")
    consistent_signals: int = Field(..., description="Signals pointing the same direction")
    method: str = Field(..., description="Method used to compute confidence")
    note: str = Field(..., description="Mandatory disclaimer about what confidence means")


# ─── Knowledge Gap Explanation ────────────────────────────────────────────────

class KnowledgeGapExplanationResponse(BaseModel):
    explanation_type: str = Field("knowledge_gap")
    topic: str
    gap_score: float
    severity: str
    priority: int
    method: str
    contributing_factors: list[ContributingFactorSchema]
    applicable_rules: list[str]
    evidence: list[ExplanationEvidenceSchema]
    confidence: ExplanationConfidenceSchema
    summary: str
    disclaimer: str
    generated_at: str
    explainer_version: str

    model_config = {"from_attributes": True}


# ─── Recommendation Explanation ───────────────────────────────────────────────

class RecommendationExplanationRequest(BaseModel):
    """Request to explain a specific recommendation."""
    recommendation_id: UUID = Field(..., description="UUID of the recommendation to explain")


class WeightsUsedSchema(BaseModel):
    gap_score: float
    mastery_deficit: float
    accuracy_deficit: float
    prerequisite_readiness: float
    engagement: float
    ml_signal: float


class RecommendationExplanationResponse(BaseModel):
    explanation_type: str = Field("recommendation")
    topic: str
    recommendation_id: str | None
    recommendation_score: float
    method: str
    contributing_factors: list[ContributingFactorSchema]
    weights_used: WeightsUsedSchema
    ml_signal_used: bool
    applicable_rules: list[str]
    evidence: list[ExplanationEvidenceSchema]
    confidence: ExplanationConfidenceSchema
    summary: str
    disclaimer: str
    generated_at: str
    explainer_version: str

    model_config = {"from_attributes": True}


# ─── Prediction Explanation ───────────────────────────────────────────────────

class PredictionExplanationRequest(BaseModel):
    """Request to explain an ML prediction."""
    topic_id: UUID = Field(..., description="Topic UUID")
    model_name: str = Field("random_forest", description="Model to explain")
    task: str = Field("mastery_classification", description="Prediction task")


class SHAPFeatureEntry(BaseModel):
    feature: str
    value: float
    shap_contribution: float
    direction: str
    interpretation: str


class PredictionExplanationResponse(BaseModel):
    explanation_type: str = Field("prediction")
    model_name: str
    model_version: str
    task: str
    predicted_class: int
    model_probability: float
    class_probabilities: dict[str, float]
    method: str
    # SHAP fields (present only when method=SHAP)
    base_value: float | None = None
    shap_values: list[float] | None = None
    top_positive_features: list[dict] | None = None
    top_negative_features: list[dict] | None = None
    # Feature-evidence fields (present when method=FEATURE_EVIDENCE)
    contributing_factors: list[ContributingFactorSchema] | None = None
    feature_values: dict | list | None = None
    applicable_rules: list[str] | None = None
    # Shared
    evidence: list[ExplanationEvidenceSchema]
    confidence: ExplanationConfidenceSchema
    summary: str
    disclaimer: str
    generated_at: str
    explainer_version: str

    model_config = {"from_attributes": True}


# ─── Difficulty Explanation ───────────────────────────────────────────────────

class DifficultyExplanationResponse(BaseModel):
    explanation_type: str = Field("difficulty")
    current_difficulty: str
    recommended_difficulty: str
    changed: bool
    direction: str
    method: str
    contributing_factors: list[ContributingFactorSchema]
    applicable_rules: list[str]
    confidence: ExplanationConfidenceSchema
    summary: str
    disclaimer: str
    generated_at: str
    explainer_version: str

    model_config = {"from_attributes": True}


# ─── Learning Path Item Explanation ──────────────────────────────────────────

class LearningPathItemExplanationResponse(BaseModel):
    explanation_type: str = Field("learning_path")
    topic_id: str
    topic_title: str
    position: int
    action_type: str
    difficulty: str
    priority: int
    recommendation_score: float
    mastery_score: float
    method: str
    contributing_factors: list[ContributingFactorSchema]
    applicable_rules: list[str]
    confidence: ExplanationConfidenceSchema
    summary: str
    disclaimer: str
    generated_at: str
    explainer_version: str

    model_config = {"from_attributes": True}


# ─── Study Plan Item Explanation ──────────────────────────────────────────────

class StudyPlanItemExplanationResponse(BaseModel):
    explanation_type: str = Field("study_plan")
    topic_id: str | None
    topic_title: str
    action_type: str | None
    priority: int | None
    estimated_minutes: int | None
    method: str
    contributing_factors: list[ContributingFactorSchema]
    applicable_rules: list[str]
    confidence: ExplanationConfidenceSchema
    summary: str
    disclaimer: str
    generated_at: str
    explainer_version: str

    model_config = {"from_attributes": True}
