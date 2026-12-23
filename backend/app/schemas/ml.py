"""
Pydantic v2 schemas for Phase 4 — Machine Learning API.
"""
from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelInfoResponse(BaseModel):
    """Metadata about a saved model artifact."""
    task: str
    model_name: str
    model_version: str
    saved_at: str | None = None
    n_features: int | None = None
    eval_metrics_summary: dict[str, float | None] = Field(default_factory=dict)
    # Deprecation fields — populated from model metadata/registry
    deprecated: bool = False
    status: str = "ACTIVE"
    deprecation_reason: str | None = None


class ModelStatusResponse(BaseModel):
    """Summary of all available trained models."""
    available_models: list[ModelInfoResponse]
    total_count: int


class PredictionRequest(BaseModel):
    """Request body for a single-student prediction."""
    topic_id: uuid.UUID = Field(description="Topic UUID to predict mastery/risk for")
    task: str = Field(
        default="mastery_classification",
        description="mastery_classification | learning_risk",
    )
    model_name: str = Field(
        default="random_forest",
        description="logistic_regression | random_forest | xgboost",
    )


class PredictionResponse(BaseModel):
    """Response from the ML prediction endpoint."""
    model_name: str
    model_version: str
    task: str
    student_id: uuid.UUID
    topic_id: uuid.UUID
    predicted_class: int
    class_probabilities: dict[str, float] = Field(
        description=(
            "Raw model class probabilities. NOT calibrated confidence. "
            "Do not present as a confidence score."
        )
    )
    prediction_score: float = Field(
        description="Predicted class / max_class, normalised to [0, 1]."
    )
    feature_values: dict[str, float]
    predicted_at: datetime
    disclaimer: str = Field(
        default="SYNTHETIC / DEMO — NOT FOR RESEARCH CONCLUSIONS"
    )


class StoredPredictionResponse(BaseModel):
    """A ModelPrediction record from the database."""
    id: uuid.UUID
    student_id: uuid.UUID
    topic_id: uuid.UUID | None
    model_name: str
    model_version: str
    prediction_type: str
    predicted_value: float
    actual_value: float | None
    feature_values: dict[str, Any]
    predicted_at: datetime

    model_config = {"from_attributes": True}


class EdNetPredictionRequest(BaseModel):
    """Domain-isolated EdNet-KT1 historical feature payload (extra/leaky keys forbidden)."""

    model_config = ConfigDict(extra="forbid")

    model_variant: Literal["baseline", "tuned"] = Field(
        default="baseline",
        description="Model variant to run: 'baseline' (10 features) or 'tuned' (24 features + Platt calibration)",
    )
    elapsed_time: float = Field(ge=0.0, le=3_600_000.0, description="Response time in milliseconds (0-3,600,000)")
    total_attempts: int = Field(ge=0, description="Cumulative prior EdNet attempts")
    previous_accuracy: float = Field(ge=0.0, le=1.0, description="Cumulative prior accuracy [0, 1]")
    recent_accuracy: float = Field(ge=0.0, le=1.0, description="Rolling prior 10-item accuracy [0, 1]")
    average_response_time: float = Field(ge=0.0, le=3_600_000.0, description="Cumulative prior mean response time (ms)")
    consecutive_wrong: int = Field(ge=0, description="Consecutive prior wrong streak")
    question_attempt_number: int = Field(ge=1, description="1-based attempt count on target question_id")
    rolling_recent_response_time: float = Field(ge=0.0, le=3_600_000.0, description="Rolling prior 10-item mean RT (ms)")
    inter_attempt_gap_seconds: float = Field(ge=0.0, le=86_400.0, description="Seconds since prior interaction")
    session_question_index: int = Field(ge=1, description="1-based item index inside current session/bundle")
    # Optional causal / item-metadata enrichment used cleanly when model_variant='tuned'
    question_id: str | None = Field(default=None, description="Optional EdNet question_id (e.g. q5012)")
    toeic_part: int | None = Field(default=None, ge=0, le=7, description="Optional TOEIC part (1-7)")
    bundle_size: int | None = Field(default=None, ge=1, le=20, description="Optional bundle size")
    tag_count: int | None = Field(default=None, ge=0, le=50, description="Optional number of question skill tags")
    same_part_prior_attempts: int | None = Field(default=None, ge=0, description="Optional prior attempts in same TOEIC part")
    same_part_prior_accuracy: float | None = Field(default=None, ge=0.0, le=1.0, description="Optional prior accuracy in same TOEIC part")


class EdNetPredictionResponse(BaseModel):
    """Domain-isolated EdNet-KT1 next-question correctness prediction response."""

    model_config = ConfigDict(protected_namespaces=())

    domain: str
    model_variant: str
    fallback_used: bool = False
    model_name: str
    model_version: str
    predicted_class: int
    probability_correct: float
    threshold_used: float
    confidence_margin: float
    calibration_method: str
    calibration_note: str
    disclaimer: str


class EdNetModelStatusResponse(BaseModel):
    """Status and non-sensitive validation summary for isolated EdNet-KT1 models."""

    model_config = ConfigDict(protected_namespaces=())

    available: bool
    tuned_available: bool = False
    available_variants: list[str] = Field(default_factory=list)
    domain: str
    model_name: str | None = None
    model_version: str | None = None
    selected_on_protocol: str | None = None
    feature_columns: list[str] = Field(default_factory=list)
    validation_summary: dict[str, float | None] = Field(default_factory=dict)
    tuned_model_name: str | None = None
    tuned_model_version: str | None = None
    tuned_feature_columns: list[str] = Field(default_factory=list)
    tuned_threshold: float | None = None
    tuned_validation_summary: dict[str, float | None] = Field(default_factory=dict)
